"""Replay saved normalized three-channel commands without projecting them again."""

import jax
import numpy as np

from algorithms.common.constraints.edge_validation import validate_native_trace
from training.commands import decode_commands
from algorithms.common.rollout.equation_engine import make_kernel


def replay_commands(native, initial, controls, goal, home, previous_speed):
    controls = np.asarray(controls, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 3 or not len(controls):
        raise ValueError("Expected a nonempty [steps, 3] saved command sequence")
    if not np.isfinite(controls).all() or np.any(np.abs(controls) > 1):
        raise ValueError("Saved normalized commands are outside physical bounds")
    physical = np.asarray(decode_commands(controls, native.env.config["commands"]))
    run = make_kernel(native.env, native=True)
    state = initial
    parts = []
    # One command per call keeps memory and compilation independent of mission length.
    for command in physical:
        state, trace = run(state, command[None])
        parts.append(jax.device_get(trace))
    trace = {
        key: np.concatenate([parts[0][key]] + [p[key][1:] for p in parts[1:]]) for key in parts[0]
    }
    check = validate_native_trace(
        trace,
        controls,
        dt_s=native.period,
        previous_speed=previous_speed,
        obstacles=native.obstacles,
        bounds=native.bounds,
    )
    ends = trace["positions_enu"][native.env.physics_steps :: native.env.physics_steps]
    goal_hits = np.flatnonzero(np.linalg.norm(ends[:, :2] - np.asarray(goal)[:2], axis=1) <= 2.0)
    goal_tick = int(goal_hits[0]) + 1 if len(goal_hits) else None
    home_tick = None
    if goal_tick is not None:
        hits = np.flatnonzero(
            np.linalg.norm(ends[goal_tick:, :2] - np.asarray(home)[:2], axis=1) <= 2.0
        )
        if len(hits):
            home_tick = goal_tick + int(hits[0]) + 1
    return (
        dict(
            goal_tick=goal_tick,
            home_tick=home_tick,
            failures=list(check.failures),
            success=bool(check.valid and home_tick is not None),
        ),
        trace,
        state,
    )
