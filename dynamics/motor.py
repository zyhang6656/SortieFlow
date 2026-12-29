"""Literal update ordering of libgazebo_motor_model.so for the plane puller."""

from __future__ import annotations
from typing import NamedTuple
import jax.numpy as jnp
from .reference import MOTOR, MotorParams


class MotorStep(NamedTuple):
    force_body: jnp.ndarray
    parent_torque_body: jnp.ndarray
    filter_state_next: jnp.ndarray
    joint_velocity_next: jnp.ndarray


def first_order_filter(previous, target, dt, p: MotorParams = MOTOR):
    previous = jnp.asarray(previous)
    target = jnp.minimum(jnp.asarray(target), p.max_rot_velocity)
    tau = jnp.where(target > previous, p.time_constant_up, p.time_constant_down)
    alpha = jnp.exp(-jnp.asarray(dt) / tau)
    return alpha * previous + (1.0 - alpha) * target


def motor_plugin_step(
    filter_state,
    joint_velocity_current,
    motor_ref,
    rotor_linear_velocity_body,
    wind_body,
    dt,
    *,
    joint_axis_body=None,
    rotor_local_z_body=None,
    motor_failure_number=0,
    p: MotorParams = MOTOR,
) -> MotorStep:
    """One GazeboMotorModel::UpdateForcesAndMoments update.

    C++ ordering preserved:
      1. read actual joint velocity and compute force/moments;
      2. update the internal first-order filter;
      3. SetVelocity(direction * filtered_ref / slowdown).
    """
    rel_wind = jnp.asarray(rotor_linear_velocity_body) - jnp.asarray(wind_body)
    # PX4 uses two distinct directions here:
    #   joint_->GlobalAxis(0) for axial/perpendicular airspeed decomposition;
    #   rotor-link local +Z for AddRelativeForce(thrust) and reaction torque.
    # The SDF pitch of 1.57 rad gives a small offset between the axes.
    if joint_axis_body is None:
        joint_axis_body = jnp.array([1.0, 0.0, 0.0], dtype=rel_wind.dtype)
    if rotor_local_z_body is None:
        rotor_local_z_body = jnp.array([1.0, 0.0, 0.0], dtype=rel_wind.dtype)
    axis = jnp.asarray(joint_axis_body, dtype=rel_wind.dtype)
    axis = axis / jnp.maximum(jnp.linalg.norm(axis), 1e-15)
    thrust_dir = jnp.asarray(rotor_local_z_body, dtype=rel_wind.dtype)
    thrust_dir = thrust_dir / jnp.maximum(jnp.linalg.norm(thrust_dir), 1e-15)

    real_motor_velocity = jnp.asarray(joint_velocity_current) * p.rotor_velocity_slowdown_sim
    force_scalar = real_motor_velocity * jnp.abs(real_motor_velocity) * p.motor_constant
    if not p.reversible:
        force_scalar = jnp.abs(force_scalar)

    v_parallel = jnp.dot(rel_wind, axis) * axis
    axial_speed = jnp.linalg.norm(v_parallel)
    scalar = jnp.clip(1.0 - axial_speed / p.max_relative_airspeed, 0.0, 1.0)
    thrust = force_scalar * scalar * thrust_dir

    v_perp = rel_wind - v_parallel
    air_drag = -jnp.abs(real_motor_velocity) * p.rotor_drag_coefficient * v_perp
    force_body = thrust + air_drag

    reaction = -p.turning_direction * force_scalar * p.moment_constant * thrust_dir
    rolling = (
        -jnp.abs(real_motor_velocity) * p.turning_direction * p.rolling_moment_coefficient * v_perp
    )
    parent_torque = reaction + rolling

    new_filter = first_order_filter(filter_state, motor_ref, dt, p)
    joint_velocity_next = p.turning_direction * new_filter / p.rotor_velocity_slowdown_sim

    # GazeboMotorModel::OnUpdate calls UpdateMotorFail *after*
    # UpdateForcesAndMoments.  Failure number 0 means no failure; otherwise
    # the plugin compares against motor_number + 1 (plane motor 4 => value 5).
    failure_number = jnp.asarray(motor_failure_number)
    failed = (failure_number > 0) & (failure_number == p.motor_number + 1)
    joint_velocity_next = jnp.where(
        failed, jnp.zeros_like(joint_velocity_next), joint_velocity_next
    )
    return MotorStep(force_body, parent_torque, new_filter, joint_velocity_next)
