"""Adapters for validating planner edges with the native MJX rollout."""

from __future__ import annotations

from typing import Any
import numpy as np

from .limits import FixedWingPlanningConstraints
from .trajectory import TrajectoryValidation, validate_trajectory


def _unbatch(value: Any) -> np.ndarray:
    array = np.asarray(value)
    return array[0] if array.ndim >= 1 and array.shape[0] == 1 else array


def native_trace_to_validation_trace(
    raw_trace: dict[str, Any],
    projected_controls: Any,
    *,
    speed_min: float = 10.0,
    speed_max: float = 20.0,
) -> dict[str, np.ndarray]:
    """Convert native_guidance observations to the planning validator schema."""
    positions = _unbatch(raw_trace["positions_enu"])
    controls = np.asarray(projected_controls)
    if controls.ndim == 3 and controls.shape[0] == 1:
        controls = controls[0]
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions_enu must have shape [T,3] or [1,T,3]")
    if controls.ndim != 2 or controls.shape[1] != 3:
        raise ValueError("projected_controls must have shape [H,3] or [1,H,3]")
    normalized_speed = controls[:, 2]
    command_speed = speed_min + (normalized_speed + 1.0) * 0.5 * (speed_max - speed_min)
    return {
        "speed_m_s": _unbatch(raw_trace["airspeed_m_s"]).astype(float),
        "command_speed_m_s": command_speed.astype(float),
        "roll_rad": _unbatch(raw_trace["roll_rad"]).astype(float),
        "flight_path_rad": _unbatch(raw_trace["flight_path_rad"]).astype(float),
        "altitude_m": positions[:, 2].astype(float),
        "contact_count": _unbatch(raw_trace["contact_count"]).astype(int),
    }


def validate_native_trace(
    raw_trace,
    projected_controls,
    *,
    dt_s,
    constraints=None,
    previous_speed=None,
    obstacles=None,
    bounds=None,
    goal=None,
    goal_radius_m=2.0,
    margin_m=3.0,
) -> TrajectoryValidation:
    """Check dense observations using the command period dt_s.

    Supply obstacles and a target to check clearance and arrival.
    """
    from algorithms.common.search.geometry import segments_clear

    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    c = constraints or FixedWingPlanningConstraints()
    if not all(np.isfinite(np.asarray(v)).all() for v in raw_trace.values()):
        return TrajectoryValidation(False, ("nonfinite",))
    u = np.asarray(projected_controls)
    if not np.isfinite(u).all():
        return TrajectoryValidation(False, ("nonfinite",))
    if u.size == 0 or np.any(np.abs(u) > 1.0 + 1e-12):
        return TrajectoryValidation(False, ("controls",))
    trace = native_trace_to_validation_trace(
        raw_trace, u, speed_min=c.speed_min_m_s, speed_max=c.speed_max_m_s
    )
    n = len(trace["speed_m_s"])
    if n < 2 or any(
        trace[k].shape != (n,)
        for k in ("speed_m_s", "roll_rad", "flight_path_rad", "altitude_m", "contact_count")
    ):
        raise ValueError("native observations require matching nonempty time axes")
    if previous_speed is not None:
        trace["command_speed_m_s"] = np.r_[previous_speed, trace["command_speed_m_s"]]
    failures = list(validate_trajectory(trace, dt_s=dt_s, constraints=c).failures)
    p = _unbatch(raw_trace["positions_enu"])
    if (obstacles is None) != (bounds is None):
        raise ValueError("obstacles and bounds must be supplied together")
    if obstacles is not None and not segments_clear(p, obstacles, bounds, margin_m):
        failures.append("clearance_or_bounds")
    if goal is not None and np.linalg.norm(p[-1] - np.asarray(goal)) > goal_radius_m:
        failures.append("terminal_arrival")
    return TrajectoryValidation(not failures, tuple(failures))
