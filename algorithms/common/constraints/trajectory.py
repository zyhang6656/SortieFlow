from __future__ import annotations
from dataclasses import dataclass
import jax.numpy as jnp
from .limits import FixedWingPlanningConstraints


@dataclass(frozen=True)
class TrajectoryValidation:
    valid: bool
    failures: tuple[str, ...]


def validate_trajectory(
    trace: dict, *, dt_s: float, constraints: FixedWingPlanningConstraints | None = None
) -> TrajectoryValidation:
    c = constraints or FixedWingPlanningConstraints()
    failures: list[str] = []
    speed = jnp.asarray(trace["speed_m_s"])
    command = jnp.asarray(trace["command_speed_m_s"])
    if not bool(jnp.all((speed >= c.speed_min_m_s) & (speed <= c.speed_max_m_s))):
        failures.append("speed")
    rates = jnp.diff(command) / dt_s
    if rates.size and not bool(jnp.all((rates >= c.accel_min_m_s2) & (rates <= c.accel_max_m_s2))):
        failures.append("command_speed_rate")
    if not bool(jnp.all(jnp.abs(jnp.asarray(trace["roll_rad"])) <= c.roll_max_rad)):
        failures.append("roll")
    gamma = jnp.asarray(trace["flight_path_rad"])
    if not bool(jnp.all((gamma >= c.flight_path_min_rad) & (gamma <= c.flight_path_max_rad))):
        failures.append("flight_path")
    altitude = jnp.asarray(trace["altitude_m"])
    if not bool(jnp.all((altitude > 0.0) & (altitude < 120.0))):
        failures.append("altitude")
    if not bool(jnp.all(jnp.asarray(trace["contact_count"]) == 0)):
        failures.append("collision")
    return TrajectoryValidation(not failures, tuple(failures))
