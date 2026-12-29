"""Fine native replay for the round-trip benchmark."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np


PHYSICS_DT_S = 0.004
COMMAND_DT_S = 0.1
STEPS_PER_COMMAND = 25


def _check_grid(physics_dt_s, command_dt_s):
    if not (
        math.isclose(physics_dt_s, PHYSICS_DT_S, abs_tol=1e-12, rel_tol=0.0)
        and math.isclose(command_dt_s, COMMAND_DT_S, abs_tol=1e-12, rel_tol=0.0)
    ):
        raise ValueError("Replay requires 0.004 s native physics and a 0.1 s command period")


def evaluate_trace(
    trace,
    controls,
    goal,
    home,
    previous_speed,
    obstacles,
    bounds,
    *,
    physics_dt_s=PHYSICS_DT_S,
    command_dt_s=COMMAND_DT_S,
    elapsed_s=None,
    wall_s=None,
):
    """Validate a recorded fine MJX trace, with sequential XY gates at command boundaries."""
    from algorithms.common.constraints.edge_validation import validate_native_trace

    _check_grid(physics_dt_s, command_dt_s)
    controls = np.asarray(controls, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 3 or not len(controls):
        raise ValueError("Expected a nonempty [commands, 3] normalized control sequence")
    goal, home = np.asarray(goal, dtype=float), np.asarray(home, dtype=float)
    if goal.shape != (3,) or home.shape != (3,) or not np.isfinite([goal, home]).all():
        raise ValueError("Expected a finite ENU goal and home")
    if obstacles is None or bounds is None or not np.isfinite(previous_speed):
        raise ValueError("Replay requires scene geometry and a finite initial command speed")

    expected_samples = len(controls) * STEPS_PER_COMMAND + 1
    positions = np.asarray(trace["positions_enu"], dtype=float)
    if positions.shape != (expected_samples, 3) or any(
        np.asarray(value).shape[:1] != (expected_samples,) for value in trace.values()
    ):
        raise ValueError(
            f"Expected {expected_samples} physics samples for {len(controls)} commands"
        )
    expected_elapsed = len(controls) * command_dt_s
    if elapsed_s is not None and not math.isclose(elapsed_s, expected_elapsed, abs_tol=1e-6):
        raise ValueError("Replay elapsed time disagrees with the fine physics grid")
    if "time_s" in trace:
        timestamps = np.asarray(trace["time_s"], dtype=float)
        if timestamps.shape != (expected_samples,) or not np.allclose(
            np.diff(timestamps), physics_dt_s, rtol=0.0, atol=1e-7
        ):
            raise ValueError("Recorded physics timestamps must advance by 0.004 s per sample")
        elapsed_s = float(timestamps[-1] - timestamps[0])

    validation = validate_native_trace(
        trace,
        controls,
        dt_s=command_dt_s,
        previous_speed=previous_speed,
        obstacles=obstacles,
        bounds=bounds,
        margin_m=3.0,
    )
    failures = list(validation.failures)
    boundaries = positions[::STEPS_PER_COMMAND]
    from algorithms.common.constraints.task_gate import DIM

    goal_error = np.linalg.norm(boundaries[:, :DIM] - goal[:DIM], axis=1)
    home_error = np.linalg.norm(boundaries[:, :DIM] - home[:DIM], axis=1)
    hits = np.flatnonzero(goal_error[1:] <= 2.0)
    goal_tick = int(hits[0]) + 1 if hits.size else None
    home_tick = None
    if goal_tick is None:
        failures.append("goal_not_reached")
    else:
        hits = np.flatnonzero(home_error[goal_tick + 1 :] <= 2.0)
        if hits.size:
            home_tick = goal_tick + int(hits[0]) + 1
        else:
            failures.append("home_not_reached_after_goal")
    goal_step = goal_tick * STEPS_PER_COMMAND if goal_tick is not None else None
    home_step = home_tick * STEPS_PER_COMMAND if home_tick is not None else None
    segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)

    def distance(start, stop):
        length = float(segment_lengths[start:stop].sum())
        return length if math.isfinite(length) else None

    return dict(
        success=not failures,
        failures=failures,
        physics_dt_s=physics_dt_s,
        command_dt_s=command_dt_s,
        samples=expected_samples,
        physics_steps=expected_samples - 1,
        command_count=len(controls),
        elapsed_s=expected_elapsed if elapsed_s is None else elapsed_s,
        wall_s=wall_s,
        goal_tick=goal_tick,
        home_tick=home_tick,
        goal_step=goal_step,
        home_step=home_step,
        goal_horizontal_error_m=float(np.linalg.norm(boundaries[goal_tick, :2] - goal[:2]))
        if goal_tick is not None
        else None,
        home_horizontal_error_m=float(np.linalg.norm(boundaries[home_tick, :2] - home[:2]))
        if home_tick is not None
        else None,
        goal_altitude_error_m=float(boundaries[goal_tick, 2] - goal[2])
        if goal_tick is not None
        else None,
        home_altitude_error_m=float(boundaries[home_tick, 2] - home[2])
        if home_tick is not None
        else None,
        outbound_distance_m=distance(0, goal_step) if goal_step is not None else None,
        return_distance_m=distance(goal_step, home_step) if home_step is not None else None,
        full_distance_m=distance(0, None),
    )


def verify_replay(native, initial, controls, goal, home, previous_speed):
    """Continuously execute saved controls in the composed, explicit MJX plant."""
    env = native.env
    _check_grid(float(env.plant.dt), float(native.period))
    if env.physics_steps != STEPS_PER_COMMAND:
        raise ValueError("Replay requires exactly 25 physics steps per command at 0.004 s")

    from env.fixedwing_env import FixedWingMJXFidelity
    from algorithms.common.rollout.continuous_replay import replay_commands

    if (
        not env.composed
        or type(env.plant) is not FixedWingMJXFidelity
        or env.plant.aero_integration != "explicit"
    ):
        raise ValueError("Replay requires the composed, explicit native MJX plant")
    _check_grid(float(env.plant.mj_model.opt.timestep), float(native.period))
    started = perf_counter()
    _, trace, final = replay_commands(native, initial, controls, goal, home, previous_speed)
    elapsed = float(final.plant_state.data.time - initial.plant_state.data.time)
    result = evaluate_trace(
        trace,
        controls,
        goal,
        home,
        previous_speed,
        native.obstacles,
        native.bounds,
        elapsed_s=elapsed,
    )
    result["wall_s"] = perf_counter() - started
    return result, trace
