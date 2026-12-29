"""Normalized controls with causal airspeed-command projection."""

import jax.numpy as jnp
from jax import lax
import torch
import math
import numpy as np
from jax.core import Tracer


def _validate_projection(u, previous_speeds, settings, dt):
    if (
        len(u.shape) != 3
        or u.shape[-1] != 3
        or u.shape[0] <= 0
        or u.shape[1] <= 0
        or previous_speeds.shape != (u.shape[0],)
    ):
        raise ValueError("projection requires [B,H,3] controls and [B] previous speeds")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    lo, hi = settings["speed_min"], settings["speed_max"]
    if isinstance(previous_speeds, torch.Tensor):
        valid = (
            torch.isfinite(previous_speeds) & (previous_speeds >= lo) & (previous_speeds <= hi)
        ).all()
        if previous_speeds.device.type == "cpu":
            if not bool(valid):
                raise ValueError("previous speeds must be finite and inside command limits")
        else:
            torch._assert_async(valid, "previous speeds must be finite and inside command limits")
    elif not isinstance(previous_speeds, Tracer):
        values = np.asarray(previous_speeds)
        if not np.isfinite(values).all() or (values < lo).any() or (values > hi).any():
            raise ValueError("previous speeds must be finite and inside command limits")


def decode_commands(u, settings):
    u = jnp.clip(jnp.asarray(u), -1.0, 1.0)
    if u.ndim < 1 or u.shape[-1] != 3:
        raise ValueError("commands must end in three controls")
    s = settings
    gamma = jnp.where(
        u[..., 1] >= 0, u[..., 1] * s["gamma_max_rad"], -u[..., 1] * s["gamma_min_rad"]
    )
    speed = s["speed_min"] + (u[..., 2] + 1) * 0.5 * (s["speed_max"] - s["speed_min"])
    return jnp.stack((u[..., 0] * s["roll_max_rad"], gamma, speed), axis=-1)


def project_controls(u, previous_speeds, settings, dt, gamma_enabled=True):
    _validate_projection(u, previous_speeds, settings, dt)
    u = jnp.clip(jnp.asarray(u), -1.0, 1.0)
    s = settings
    lo, hi = s["speed_min"], s["speed_max"]
    desired = lo + (u[..., 2] + 1) * 0.5 * (hi - lo)

    def step(prev, target):
        speed = jnp.clip(
            jnp.clip(target, prev + s["accel_min"] * dt, prev + s["accel_max"] * dt), lo, hi
        )
        return speed, speed

    _, speeds = lax.scan(
        step,
        jnp.clip(jnp.asarray(previous_speeds, dtype=u.dtype), lo, hi),
        jnp.swapaxes(desired, 0, 1),
    )
    return (
        u.at[..., 1]
        .set(jnp.where(gamma_enabled, u[..., 1], 0.0))
        .at[..., 2]
        .set(2 * (jnp.swapaxes(speeds, 0, 1) - lo) / (hi - lo) - 1)
    )
