"""Convert between MJX world ENU/body FLU and controller NED/body FRD frames."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

try:
    from ..dynamics.reference import JOINT_LIMIT
except ImportError:  # project root on sys.path
    from dynamics.reference import JOINT_LIMIT


class AircraftObservation(NamedTuple):
    """Simulator-independent aircraft state presented to a controller/policy."""

    position_ned: jnp.ndarray
    velocity_ned: jnp.ndarray
    quaternion_wxyz: jnp.ndarray
    angular_velocity_frd: jnp.ndarray
    true_airspeed_m_s: jnp.ndarray


class AircraftCommand(NamedTuple):
    """Low-level semantic fixed-wing command.

    Surface fields are physical joint deflections in radians.  Positive
    aileron is a positive/right-bank roll command for this aircraft; positive
    elevator is nose-up; positive rudder is nose-right.  Throttle is [0, 1].
    """

    aileron_rad: jnp.ndarray
    elevator_rad: jnp.ndarray
    rudder_rad: jnp.ndarray
    throttle: jnp.ndarray


def enu_to_ned(vector):
    """Convert a vector from ENU [E,N,U] to NED [N,E,D]."""
    v = jnp.asarray(vector)
    return jnp.stack((v[1], v[0], -v[2]))


def flu_to_frd(vector):
    """Convert a body vector from FLU [F,L,U] to FRD [F,R,D]."""
    v = jnp.asarray(vector)
    return jnp.stack((v[0], -v[1], -v[2]))


def quat_flu_enu_to_frd_ned(quaternion_wxyz):
    """Convert body-FLU->world-ENU quaternion to body-FRD->world-NED.

    The fixed frame changes are proper rotations:
      ENU->NED = 180 deg about (1,1,0)/sqrt(2)
      FRD->FLU = 180 deg about +X
    Their quaternion products reduce to the linear map below.
    """
    q = jnp.asarray(quaternion_wxyz)
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1e-15, dtype=q.dtype))
    w, x, y, z = q
    s = jnp.asarray(jnp.sqrt(0.5), dtype=q.dtype)
    out = s * jnp.stack((-(w + z), -(x + y), -x + y, -w + z))
    return out / jnp.maximum(jnp.linalg.norm(out), jnp.asarray(1e-15, dtype=q.dtype))


def command_to_native_ctrl(command: AircraftCommand):
    """Clip and pack [aileron, elevator, rudder, throttle]."""
    a = jnp.asarray(command.aileron_rad)
    e = jnp.asarray(command.elevator_rad, dtype=a.dtype)
    r = jnp.asarray(command.rudder_rad, dtype=a.dtype)
    t = jnp.asarray(command.throttle, dtype=a.dtype)
    lo = jnp.asarray(JOINT_LIMIT[0], dtype=a.dtype)
    hi = jnp.asarray(JOINT_LIMIT[1], dtype=a.dtype)
    return jnp.stack(
        (
            jnp.clip(a, lo, hi),
            jnp.clip(e, lo, hi),
            jnp.clip(r, lo, hi),
            jnp.clip(t, jnp.asarray(0.0, dtype=a.dtype), jnp.asarray(1.0, dtype=a.dtype)),
        )
    )


def command_to_px4_controls(command: AircraftCommand):
    """Map controls to nine Gazebo MAVLink channels with neutral flaps."""
    a = jnp.asarray(command.aileron_rad)
    e = jnp.asarray(command.elevator_rad, dtype=a.dtype)
    r = jnp.asarray(command.rudder_rad, dtype=a.dtype)
    t = jnp.asarray(command.throttle, dtype=a.dtype)
    lo = jnp.asarray(JOINT_LIMIT[0], dtype=a.dtype)
    hi = jnp.asarray(JOINT_LIMIT[1], dtype=a.dtype)

    a = jnp.clip(a, lo, hi)
    e = jnp.clip(e, lo, hi)
    r = jnp.clip(r, lo, hi)
    t = jnp.clip(t, jnp.asarray(0.0, dtype=a.dtype), jnp.asarray(1.0, dtype=a.dtype))

    u = jnp.zeros((9,), dtype=a.dtype)
    # Negative left and positive right deflection produce positive Mx.
    u = u.at[2].set(r)
    u = u.at[4].set(t)
    u = u.at[5].set(-a)
    u = u.at[6].set(a)
    u = u.at[7].set(e)
    return u
