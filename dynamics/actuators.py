"""Exact actuator channel mapping from plane.sdf.jinja mavlink_interface."""

from __future__ import annotations
from typing import NamedTuple
import jax.numpy as jnp
from .reference import MOTOR


class PX4PlaneCommands(NamedTuple):
    rudder: jnp.ndarray
    motor_ref: jnp.ndarray
    left_aileron: jnp.ndarray
    right_aileron: jnp.ndarray
    elevator: jnp.ndarray
    left_flap: jnp.ndarray
    right_flap: jnp.ndarray

    def deflections(self) -> jnp.ndarray:
        # LiftDragPlugin order.
        return jnp.stack(
            (
                self.left_aileron,
                self.right_aileron,
                self.left_flap,
                self.right_flap,
                self.elevator,
                self.rudder,
            )
        )


def map_px4_controls(actuator_controls, armed: bool = True) -> PX4PlaneCommands:
    """Port of gazebo_mavlink_interface channel scaling for this SDF.

    actuator_controls must contain at least indices 0..8.  The plane uses:
      2 rudder, 3 left flap, 4 puller motor, 5 left aileron,
      6 right aileron, 7 elevator, 8 right flap.
    No aileron/flap coupling is introduced here.
    """
    u = jnp.asarray(actuator_controls)
    if u.shape[0] < 9:
        raise ValueError("PX4 plane actuator_controls must contain at least 9 channels")
    z = jnp.asarray(0.0, dtype=u.dtype)
    armed_f = jnp.asarray(armed)

    def choose(x):
        return jnp.where(armed_f, x, z)

    return PX4PlaneCommands(
        rudder=choose(u[2]),
        motor_ref=choose(u[4] * MOTOR.max_rot_velocity),
        left_aileron=choose(u[5]),
        right_aileron=choose(u[6]),
        elevator=choose(u[7]),
        left_flap=choose(-u[3]),
        right_flap=choose(-u[8]),
    )
