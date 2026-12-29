"""Compute PX4 aerodynamic and motor loads from the current joint and motor state.

The MAVLink interface updates actuator references later in the Gazebo step.
"""

from __future__ import annotations
from typing import NamedTuple
import jax.numpy as jnp

from .aero import aero_wrench_body
from .motor import motor_plugin_step
from .reference import ROTOR_POS


class AircraftLoads(NamedTuple):
    base_force_body: jnp.ndarray
    base_torque_body: jnp.ndarray
    rotor_force_body: jnp.ndarray
    motor_filter_state_next: jnp.ndarray
    rotor_joint_velocity_next: jnp.ndarray


def compute_plugin_loads(
    v_body,
    omega_body,
    wind_body,
    surface_deflections_current,
    motor_filter_state,
    rotor_joint_velocity_current,
    motor_ref_current,
    dt,
    rotor_joint_position_current=0.0,
    motor_failure_number=0,
    motor_load_scale=1.0,
    *,
    aero_drag_scale=1.0,
):
    """Loads produced by the aerodynamic and motor plugins this update.

    The six deflections are in the exact plugin order:
    left aileron, right aileron, left flap, right flap, elevator, rudder.
    They are the positions already present on the Gazebo joints when the
    LiftDragPlugin callbacks execute.
    ``aero_drag_scale`` multiplies the surface drag coefficient.
    """
    d = jnp.asarray(surface_deflections_current)
    aero_f, aero_m = aero_wrench_body(
        v_body, omega_body, wind_body, d, aero_drag_scale=aero_drag_scale
    )

    # The rotor link origin is at +0.3 m along base X. Gazebo's
    # rotor_puller::WorldLinearVel therefore includes omega x r.
    r = jnp.asarray(ROTOR_POS, dtype=jnp.asarray(v_body).dtype)
    rotor_v = jnp.asarray(v_body) + jnp.cross(jnp.asarray(omega_body), r)
    # The +X hinge rotates the pitched rotor frame by R_x(q) R_y(1.57).
    # The thrust direction follows the rotor-local +Z axis.
    theta = jnp.asarray(1.57, dtype=jnp.asarray(v_body).dtype)
    q = jnp.asarray(rotor_joint_position_current, dtype=theta.dtype)
    rotor_z_in_base = jnp.array(
        [
            jnp.sin(theta),
            -jnp.sin(q) * jnp.cos(theta),
            jnp.cos(q) * jnp.cos(theta),
        ],
        dtype=theta.dtype,
    )
    joint_axis_in_base = jnp.array([1.0, 0.0, 0.0], dtype=theta.dtype)

    mo = motor_plugin_step(
        motor_filter_state,
        rotor_joint_velocity_current,
        motor_ref_current,
        rotor_v,
        wind_body,
        dt,
        joint_axis_body=joint_axis_in_base,
        rotor_local_z_body=rotor_z_in_base,
        motor_failure_number=motor_failure_number,
    )
    motor_scale = jnp.asarray(motor_load_scale, dtype=jnp.asarray(aero_f).dtype)
    return AircraftLoads(
        aero_f,
        aero_m + motor_scale * mo.parent_torque_body,
        motor_scale * mo.force_body,
        mo.filter_state_next,
        mo.joint_velocity_next,
    )
