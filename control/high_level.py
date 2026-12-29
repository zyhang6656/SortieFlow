"""Track bank angle, flight-path angle and true airspeed.

Commands use [phi_c, gamma_c, Va_c] in FRD/NED coordinates. Positive gamma_c
commands a climb. The controller adds feedback to straight-level trim commands.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import jax.numpy as jnp
import numpy as np

try:  # package import
    from ..interfaces.aircraft_api import AircraftCommand, AircraftObservation
    from ..dynamics.reference import GRAVITY, JOINT_LIMIT, MOTOR
    from ..dynamics.trim import solve_straight_level_trim
except ImportError:  # project root on sys.path
    from interfaces.aircraft_api import AircraftCommand, AircraftObservation
    from dynamics.reference import GRAVITY, JOINT_LIMIT, MOTOR
    from dynamics.trim import solve_straight_level_trim


class HighLevelCommand(NamedTuple):
    """Research-level fixed-wing command."""

    roll_rad: jnp.ndarray
    flight_path_rad: jnp.ndarray
    airspeed_m_s: jnp.ndarray


class AnalyticControllerGains(NamedTuple):
    """Small set of transparent feedback gains.

    Units are chosen so the four equations directly produce actuator radians
    (or normalized throttle).  These are the fixed Stage-1A planning gains for
    the MJX aircraft model.
    """

    roll_error_to_aileron: float = 1.50
    roll_rate_damping: float = 0.35
    flight_path_error_to_elevator: float = 3.00
    pitch_rate_damping: float = 0.55
    yaw_rate_tracking: float = 0.18
    airspeed_error_to_throttle: float = 0.30
    minimum_turn_speed_m_s: float = 4.0
    minimum_propeller_factor: float = 0.05
    # Opt-in bank-load trim and coordinated-turn pitch-rate compensation.
    turn_compensation: float = 1.0


class TrimSchedule(NamedTuple):
    """JAX arrays containing straight-level low-level trim versus airspeed."""

    speeds_m_s: jnp.ndarray
    aileron_rad: jnp.ndarray
    elevator_rad: jnp.ndarray
    rudder_rad: jnp.ndarray
    throttle: jnp.ndarray


class ControllerTelemetry(NamedTuple):
    """Quantities useful for Viewer diagnostics and later validation."""

    roll_rad: jnp.ndarray
    flight_path_rad: jnp.ndarray
    airspeed_m_s: jnp.ndarray
    roll_error_rad: jnp.ndarray
    flight_path_error_rad: jnp.ndarray
    airspeed_error_m_s: jnp.ndarray
    desired_yaw_rate_rad_s: jnp.ndarray
    trim_ctrl: jnp.ndarray
    throttle_energy_feedforward: jnp.ndarray
    desired_pitch_rate_rad_s: jnp.ndarray
    turn_trim_speed_m_s: jnp.ndarray


def quaternion_to_roll(quaternion_wxyz):
    """Return aerospace roll from a body-FRD -> world-NED quaternion."""
    q = jnp.asarray(quaternion_wxyz)
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1e-15, dtype=q.dtype))
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    return jnp.arctan2(sinr_cosp, cosr_cosp)


def flight_path_angle_from_velocity_ned(velocity_ned):
    """Return flight-path angle, positive for climb, from a NED velocity."""
    v = jnp.asarray(velocity_ned)
    horizontal = jnp.sqrt(v[0] * v[0] + v[1] * v[1])
    return jnp.arctan2(-v[2], horizontal)


def build_trim_schedule(
    *,
    speeds_m_s: Sequence[float] = (10.0, 12.0, 14.0, 16.0),
    mass_kg: float = 1.55,
) -> TrimSchedule:
    """Precompute straight-level trim values for runtime interpolation."""
    speeds = np.asarray(tuple(float(v) for v in speeds_m_s), dtype=float)
    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError("speeds_m_s must contain at least one speed")
    if np.any(speeds <= 0.0):
        raise ValueError("all trim speeds must be positive")
    if speeds.size > 1 and np.any(np.diff(speeds) <= 0.0):
        raise ValueError("trim speeds must be strictly increasing")

    trims = [solve_straight_level_trim(speed_m_s=float(v), mass_kg=mass_kg) for v in speeds]
    dtype = jnp.float64
    return TrimSchedule(
        speeds_m_s=jnp.asarray(speeds, dtype=dtype),
        aileron_rad=jnp.asarray([t.aileron_rad for t in trims], dtype=dtype),
        elevator_rad=jnp.asarray([t.elevator_rad for t in trims], dtype=dtype),
        rudder_rad=jnp.asarray([t.rudder_rad for t in trims], dtype=dtype),
        throttle=jnp.asarray([t.throttle for t in trims], dtype=dtype),
    )


def _interp(schedule_x, values, x):
    """JAX interpolation with explicit single-point support."""
    schedule_x = jnp.asarray(schedule_x)
    values = jnp.asarray(values)
    x = jnp.asarray(x, dtype=values.dtype)
    return jnp.where(
        schedule_x.shape[0] == 1,
        values[0],
        jnp.interp(x, schedule_x, values),
    )


def interpolate_trim(schedule: TrimSchedule, airspeed_m_s):
    """Return ``[aileron,elevator,rudder,throttle]`` trim at an airspeed."""
    speed = jnp.asarray(airspeed_m_s)
    return jnp.stack(
        (
            _interp(schedule.speeds_m_s, schedule.aileron_rad, speed),
            _interp(schedule.speeds_m_s, schedule.elevator_rad, speed),
            _interp(schedule.speeds_m_s, schedule.rudder_rad, speed),
            _interp(schedule.speeds_m_s, schedule.throttle, speed),
        )
    )


def _energy_feedforward_throttle(
    trim_throttle,
    commanded_airspeed,
    commanded_flight_path,
    *,
    mass_kg: float,
    gains: AnalyticControllerGains,
):
    """Approximate constant-speed climb/descent throttle from energy balance.

    Around straight-level trim, the frozen propeller model gives approximately
    ``T = C(V) * throttle**2``.  A constant-speed climb needs incremental thrust
    ``m*g*sin(gamma_c)``.  Solving the resulting algebraic equation gives a
    physically interpretable feed-forward term with no learned parameters.
    """
    dtype = jnp.result_type(trim_throttle, commanded_airspeed, commanded_flight_path)
    g = jnp.asarray(abs(float(GRAVITY[2])), dtype=dtype)
    speed = jnp.asarray(commanded_airspeed, dtype=dtype)
    gamma = jnp.asarray(commanded_flight_path, dtype=dtype)
    throttle0 = jnp.asarray(trim_throttle, dtype=dtype)

    axial_factor = 1.0 - speed / jnp.asarray(MOTOR.max_relative_airspeed, dtype=dtype)
    axial_factor = jnp.maximum(
        axial_factor,
        jnp.asarray(gains.minimum_propeller_factor, dtype=dtype),
    )
    thrust_coeff = (
        jnp.asarray(MOTOR.motor_constant, dtype=dtype)
        * jnp.asarray(MOTOR.max_rot_velocity, dtype=dtype) ** 2
        * axial_factor
    )
    throttle_sq = throttle0 * throttle0 + (
        jnp.asarray(mass_kg, dtype=dtype) * g * jnp.sin(gamma) / thrust_coeff
    )
    return jnp.sqrt(jnp.maximum(throttle_sq, jnp.asarray(0.0, dtype=dtype)))


def analytic_high_level_control(
    observation: AircraftObservation,
    command: HighLevelCommand,
    trim_schedule: TrimSchedule,
    gains: AnalyticControllerGains = AnalyticControllerGains(),
    *,
    wind_ned=(0.0, 0.0, 0.0),
    mass_kg: float = 1.55,
):
    """Map ``[phi_c,gamma_c,Va_c]`` to the Unified Aircraft API command.

    The function is stateless and JAX compatible.  ``wind_ned`` is optional;
    with zero wind the measured flight-path angle is ground- and air-relative.
    """
    phi_c = jnp.asarray(command.roll_rad)
    gamma_c = jnp.asarray(command.flight_path_rad, dtype=phi_c.dtype)
    va_c = jnp.asarray(command.airspeed_m_s, dtype=phi_c.dtype)

    phi = quaternion_to_roll(observation.quaternion_wxyz).astype(phi_c.dtype)
    wind = jnp.asarray(wind_ned, dtype=observation.velocity_ned.dtype)
    air_velocity_ned = jnp.asarray(observation.velocity_ned) - wind
    gamma = flight_path_angle_from_velocity_ned(air_velocity_ned).astype(phi_c.dtype)
    va = jnp.asarray(observation.true_airspeed_m_s, dtype=phi_c.dtype)
    p, q, r = jnp.asarray(observation.angular_velocity_frd, dtype=phi_c.dtype)

    trim = interpolate_trim(trim_schedule, va_c).astype(phi_c.dtype)
    e_phi = phi_c - phi
    e_gamma = gamma_c - gamma
    e_va = va_c - va

    # Approximate the bank load factor n=1/cos(phi) with an equivalent
    # straight-level trim speed V/sqrt(n). Only elevator trim is adjusted.
    # Limit compensation to 60 deg; interpolation clamps to the trim table.
    turn_bank = jnp.clip(phi, -jnp.pi / 3.0, jnp.pi / 3.0)
    turn_trim_speed = va_c * jnp.sqrt(jnp.cos(turn_bank))
    turn_elevator = interpolate_trim(trim_schedule, turn_trim_speed)[1]
    speed_for_turn = jnp.maximum(va, jnp.asarray(gains.minimum_turn_speed_m_s, dtype=phi_c.dtype))
    g = jnp.asarray(abs(float(GRAVITY[2])), dtype=phi_c.dtype)
    # With small pitch, q_turn = yaw_rate * sin(phi) and
    # yaw_rate = g*tan(phi)/V. This is positive for either bank direction.
    q_turn = g * jnp.sin(turn_bank) * jnp.tan(turn_bank) / speed_for_turn
    turn_scale = jnp.asarray(gains.turn_compensation, dtype=phi_c.dtype)
    desired_pitch_rate = turn_scale * q_turn

    aileron = (
        trim[0]
        + jnp.asarray(gains.roll_error_to_aileron, dtype=phi_c.dtype) * e_phi
        - jnp.asarray(gains.roll_rate_damping, dtype=phi_c.dtype) * p
    )
    elevator = (
        trim[1]
        + turn_scale * (turn_elevator - trim[1])
        + jnp.asarray(gains.flight_path_error_to_elevator, dtype=phi_c.dtype) * e_gamma
        - jnp.asarray(gains.pitch_rate_damping, dtype=phi_c.dtype) * (q - desired_pitch_rate)
    )

    speed_for_turn = jnp.maximum(
        va,
        jnp.asarray(gains.minimum_turn_speed_m_s, dtype=phi_c.dtype),
    )
    g = jnp.asarray(abs(float(GRAVITY[2])), dtype=phi_c.dtype)
    desired_yaw_rate = g * jnp.sin(phi) / speed_for_turn
    rudder = trim[2] + jnp.asarray(gains.yaw_rate_tracking, dtype=phi_c.dtype) * (
        desired_yaw_rate - r
    )

    throttle_ff = _energy_feedforward_throttle(
        trim[3], va_c, gamma_c, mass_kg=mass_kg, gains=gains
    ).astype(phi_c.dtype)
    throttle = throttle_ff + jnp.asarray(gains.airspeed_error_to_throttle, dtype=phi_c.dtype) * e_va

    lo = jnp.asarray(JOINT_LIMIT[0], dtype=phi_c.dtype)
    hi = jnp.asarray(JOINT_LIMIT[1], dtype=phi_c.dtype)
    low_level = AircraftCommand(
        aileron_rad=jnp.clip(aileron, lo, hi),
        elevator_rad=jnp.clip(elevator, lo, hi),
        rudder_rad=jnp.clip(rudder, lo, hi),
        throttle=jnp.clip(
            throttle, jnp.asarray(0.0, dtype=phi_c.dtype), jnp.asarray(1.0, dtype=phi_c.dtype)
        ),
    )
    telemetry = ControllerTelemetry(
        roll_rad=phi,
        flight_path_rad=gamma,
        airspeed_m_s=va,
        roll_error_rad=e_phi,
        flight_path_error_rad=e_gamma,
        airspeed_error_m_s=e_va,
        desired_yaw_rate_rad_s=desired_yaw_rate,
        trim_ctrl=trim,
        throttle_energy_feedforward=throttle_ff,
        desired_pitch_rate_rad_s=desired_pitch_rate,
        turn_trim_speed_m_s=turn_trim_speed,
    )
    return low_level, telemetry
