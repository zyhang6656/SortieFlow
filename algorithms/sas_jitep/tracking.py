"""Execute SAS*+JITEP waypoint plans."""

import numpy as np

from algorithms.common.constraints.task_gate import DIM
from algorithms.common.tracking.waypoint import waypoint_command


def track_jitep_plan(world, plan):
    """Fly the selected SAS waypoints in order without reading predicted controls."""
    import jax
    from time import perf_counter
    from algorithms.common.rollout.replay import evaluate_trace
    from algorithms.common.rollout.equation_engine import make_kernel

    points = np.asarray(plan["waypoints_enu"])
    split = int(plan["waypoint_split"])
    lookahead = float(plan["lookahead_m"]) or None
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not 0 < split < len(points)
    ):
        raise ValueError("Invalid roundtrip waypoints")
    native = world.engine
    limit = native.env.config["commands"]["roll_max_rad"]
    state = world.initial
    obs = native.env.observation_one(state)
    gates = {split: np.asarray(world.task.goal_enu), len(points): np.asarray(world.task.start_enu)}
    if native.env.physics_steps != 25 or not np.isclose(native.dt, 0.004):
        raise ValueError("Expected 25 native 4 ms steps per command")
    advance = make_kernel(native.env, native=True, full_observation=True)
    started = perf_counter()
    controls, captures, parts = [], [], []
    for index, point in enumerate(points, 1):
        start = np.asarray(obs["positions_enu"])
        for _ in range(int(plan["max_segment_commands"])):
            command, normalized = waypoint_command(
                start,
                point,
                np.asarray(obs["positions_enu"]),
                np.asarray(obs["velocities_enu"]),
                float(obs["airspeed_m_s"]),
                limit,
                lookahead,
            )
            state, trace = advance(state, command[None])
            trace = jax.device_get(trace)
            parts.append(trace)
            controls.append(normalized)
            obs = {
                key: np.asarray(trace[key][-1])
                for key in ("positions_enu", "velocities_enu", "airspeed_m_s")
            }
            location = obs["positions_enu"]
            gate_ok = (
                index not in gates or np.linalg.norm(location[:DIM] - gates[index][:DIM]) <= 2.0
            )
            if gate_ok and np.linalg.norm(location[:DIM] - point[:DIM]) <= 2.0:
                captures.append(len(controls))
                break
        else:
            break
    controls = np.asarray(controls)
    trace = {
        key: np.concatenate([parts[0][key]] + [part[key][1:] for part in parts[1:]])
        for key in parts[0]
    }
    result = evaluate_trace(
        trace,
        controls,
        world.task.goal_enu,
        world.task.start_enu,
        world.task.initial_speed,
        native.obstacles,
        native.bounds,
        wall_s=perf_counter() - started,
    )
    result.update(waypoints_reached=len(captures), waypoint_count=len(points))
    if len(captures) != len(points):
        result.update(success=False, failures=[*result.get("failures", []), "waypoint_miss"])
    return result, dict(controls=controls, waypoint_ticks=np.asarray(captures, dtype=int), **trace)
