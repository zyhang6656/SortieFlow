"""Solve straight-level flight equilibrium at the requested airspeed."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax.numpy as jnp

from .reference import (
    GRAVITY,
    MOTOR,
    ROTOR_MASS,
    ROTOR_POS,
    SURFACE_LINKS,
    SURFACE_MASS,
)
from .wrench import compute_plugin_loads


class StraightLevelTrim(NamedTuple):
    speed_m_s: float
    pitch_y_rad: float
    aileron_rad: float
    elevator_rad: float
    rudder_rad: float
    throttle: float


def _rotation_body_to_world_pitch_y(pitch_y_rad: float) -> np.ndarray:
    """Body-to-world rotation for a pure MuJoCo +Y pitch rotation."""
    c = float(np.cos(pitch_y_rad))
    s = float(np.sin(pitch_y_rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def trim_surface_deflections(trim: StraightLevelTrim) -> np.ndarray:
    """Return six LiftDrag joint deflections in plugin order."""
    return np.array(
        [
            -trim.aileron_rad,
            trim.aileron_rad,
            0.0,
            0.0,
            trim.elevator_rad,
            trim.rudder_rad,
        ],
        dtype=float,
    )


def trim_quaternion_wxyz(trim: StraightLevelTrim) -> np.ndarray:
    """MuJoCo wxyz quaternion for the trim body's +Y rotation."""
    half = 0.5 * trim.pitch_y_rad
    return np.array([np.cos(half), 0.0, np.sin(half), 0.0], dtype=float)


def _vector_to_trim(x: np.ndarray, speed_m_s: float) -> StraightLevelTrim:
    return StraightLevelTrim(
        speed_m_s=float(speed_m_s),
        pitch_y_rad=float(x[0]),
        aileron_rad=float(x[1]),
        elevator_rad=float(x[2]),
        rudder_rad=float(x[3]),
        throttle=float(x[4]),
    )


def _axis_angle_matrix(axis, angle: float) -> np.ndarray:
    """Return the rotation matrix for an SDF hinge axis."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


def _distributed_gravity_torque_body(
    trim: StraightLevelTrim, gravity_body_accel: np.ndarray
) -> np.ndarray:
    """Compute gravity torque from the rotor and surface mass offsets."""
    g_body = np.asarray(gravity_body_accel, dtype=float)
    torque = np.cross(
        np.asarray(ROTOR_POS, dtype=float),
        float(ROTOR_MASS) * g_body,
    )

    deflections = trim_surface_deflections(trim)
    link_names = (
        "left_elevon",
        "right_elevon",
        "left_flap",
        "right_flap",
        "elevator",
        "rudder",
    )
    for name, angle in zip(link_names, deflections):
        link = SURFACE_LINKS[name]
        joint = np.asarray(link["joint"], dtype=float)
        inertial_zero = np.asarray(link["inertial"], dtype=float)
        rel_zero = inertial_zero - joint
        rel = _axis_angle_matrix(link["axis"], float(angle)) @ rel_zero
        com = joint + rel
        torque = torque + np.cross(com, float(SURFACE_MASS) * g_body)

    return torque


def straight_level_trim_residual(
    trim: StraightLevelTrim,
    *,
    speed_m_s: float | None = None,
    mass_kg: float = 1.55,
) -> np.ndarray:
    """Return scaled longitudinal/lateral force-moment equilibrium residual.

    The five residuals are body X force, body Z force, and body X/Y/Z moments.
    Straight level flight fixes world velocity to ``[V, 0, 0]`` and zero body
    angular rate.  The motor filter and rotor joint are initialized at their
    steady values for the requested throttle.
    """
    speed = trim.speed_m_s if speed_m_s is None else float(speed_m_s)
    R_bw = _rotation_body_to_world_pitch_y(trim.pitch_y_rad)
    v_world = np.array([speed, 0.0, 0.0], dtype=float)
    v_body = R_bw.T @ v_world

    motor_ref = float(np.clip(trim.throttle, 0.0, 1.0)) * MOTOR.max_rot_velocity
    rotor_joint_velocity = MOTOR.turning_direction * motor_ref / MOTOR.rotor_velocity_slowdown_sim
    deflections = trim_surface_deflections(trim)

    loads = compute_plugin_loads(
        v_body=jnp.asarray(v_body),
        omega_body=jnp.zeros(3),
        wind_body=jnp.zeros(3),
        surface_deflections_current=jnp.asarray(deflections),
        motor_filter_state=jnp.asarray(motor_ref),
        rotor_joint_velocity_current=jnp.asarray(rotor_joint_velocity),
        rotor_joint_position_current=jnp.asarray(0.0),
        motor_ref_current=jnp.asarray(motor_ref),
        dt=0.004,
    )

    force_body = np.asarray(loads.base_force_body + loads.rotor_force_body, dtype=float)
    torque_body = np.asarray(loads.base_torque_body, dtype=float)
    torque_body = torque_body + np.cross(
        np.asarray(ROTOR_POS, dtype=float),
        np.asarray(loads.rotor_force_body, dtype=float),
    )
    gravity_accel_body = R_bw.T @ np.asarray(GRAVITY, dtype=float)
    gravity_body = float(mass_kg) * gravity_accel_body
    gravity_torque_body = _distributed_gravity_torque_body(trim, gravity_accel_body)
    net_force = force_body + gravity_body
    net_torque = torque_body + gravity_torque_body

    # Scaling keeps Newton updates well-conditioned while preserving zeros.
    return np.array(
        [
            net_force[0] / 10.0,
            net_force[2] / 10.0,
            net_torque[0],
            net_torque[1],
            net_torque[2],
        ],
        dtype=float,
    )


def solve_straight_level_trim(
    *,
    speed_m_s: float = 12.0,
    mass_kg: float = 1.55,
    max_iterations: int = 12,
    tolerance: float = 1e-8,
) -> StraightLevelTrim:
    """Solve straight-level trim with damped finite-difference Newton steps.

    No SciPy dependency is required.  The solver only runs at initialization,
    so a small dense 5x5 finite-difference Jacobian is preferable to adding a
    runtime dependency or putting optimization inside the MJX physics loop.
    """
    if speed_m_s <= 0.0:
        raise ValueError("speed_m_s must be positive")
    if mass_kg <= 0.0:
        raise ValueError("mass_kg must be positive")

    # [pitch_y, aileron, elevator, rudder, throttle]
    x = np.array([0.0, 0.0, 0.0, 0.0, 0.30], dtype=float)
    lo = np.array([-0.35, -0.53, -0.53, -0.53, 0.0], dtype=float)
    hi = np.array([+0.35, +0.53, +0.53, +0.53, 1.0], dtype=float)
    fd_step = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4], dtype=float)

    def residual_at(vec: np.ndarray) -> np.ndarray:
        return straight_level_trim_residual(
            _vector_to_trim(vec, speed_m_s),
            mass_kg=mass_kg,
        )

    for _ in range(max_iterations):
        r = residual_at(x)
        rnorm = float(np.linalg.norm(r))
        if rnorm < tolerance:
            return _vector_to_trim(x, speed_m_s)

        jac = np.empty((5, 5), dtype=float)
        for col in range(5):
            xp = x.copy()
            xm = x.copy()
            xp[col] += fd_step[col]
            xm[col] -= fd_step[col]
            jac[:, col] = (residual_at(xp) - residual_at(xm)) / (2.0 * fd_step[col])

        step, *_ = np.linalg.lstsq(jac, -r, rcond=None)
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
            candidate = np.clip(x + alpha * step, lo, hi)
            if np.linalg.norm(residual_at(candidate)) < rnorm:
                x = candidate
                improved = True
                break
        if not improved:
            break

    trim = _vector_to_trim(x, speed_m_s)
    residual = straight_level_trim_residual(trim, mass_kg=mass_kg)
    raise RuntimeError(
        f"straight-level trim solve did not converge; residual norm={np.linalg.norm(residual):.3e}"
    )
