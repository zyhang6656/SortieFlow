"""Project-specific closed-loop execution of the optimized time history."""

import numpy as np

from algorithms.sfc_scp.guidance import guidance
from algorithms.common.constraints.task_gate import DIM
from algorithms.common.tracking.waypoint_bank import waypoint_bank_rad

DEFAULT_TRACKER = "rolling_25m"
ROLLING_LOOKAHEAD_M = 25.0


def dedicated(reference, position, velocity):
    p, speed, yaw, gamma = reference[:3], *reference[3:6]
    nx, ny, nz = reference[6:]
    along = np.array([np.cos(yaw), np.sin(yaw)])
    error = p - position
    cross = along[0] * error[1] - along[1] * error[0]
    desired = yaw + np.arctan2(cross, 18.0)
    yaw_error = desired - np.arctan2(velocity[1], velocity[0])
    bank = -np.arctan2(ny, nz) - 0.95 * np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
    climb = gamma + np.arctan2(error[2], 25.0)
    return np.array(
        [bank, climb, speed + 0.22 * (along @ error[:2]) + 0.25 * 9.80665 * (nx - np.sin(gamma))]
    )


def metrics(actual, nodes, boxes):
    # Piecewise-linear reference, nearest horizontal segment, including both endpoints.
    a, delta = nodes[:-1, :2], np.diff(nodes[:, :2], axis=0)
    length2 = np.maximum(np.sum(delta**2, axis=1), 1e-16)
    errors, clearance = [], np.inf
    for block in np.array_split(actual, max(1, int(np.ceil(len(actual) / 256)))):
        offset = block[:, None, :2] - a
        t = np.clip(np.sum(offset * delta, axis=2) / length2, 0.0, 1.0)
        errors.extend(np.min(np.linalg.norm(offset - t[:, :, None] * delta, axis=2), axis=1))
        distances = abs(block[:, None] - boxes[:, :3]) - boxes[:, 3:]
        signed = np.linalg.norm(np.maximum(distances, 0.0), axis=2) + np.minimum(
            distances.max(axis=2), 0.0
        )
        clearance = min(clearance, signed.min())
    return dict(
        horizontal_rms_m=float(np.sqrt(np.mean(np.square(errors)))),
        min_obstacle_clearance_m=float(clearance),
    )


def execute_jitep(world, trajectory):
    """Execute ordered SCP knots with the same capture-state kernel as native JITEP."""
    import jax
    from algorithms.common.rollout.waypoint_rollout import _native_waypoint_kernel
    from algorithms.common.constraints.batch_validation import first_entry
    from algorithms.common.rollout.replay import verify_replay

    engine, state = world.engine, world.initial
    if (
        abs(engine.period - 0.1) > 1e-12
        or abs(engine.dt - 0.004) > 1e-12
        or engine.env.physics_steps != 25
    ):
        raise ValueError("JITEP requires 25 native 4 ms steps per command")
    kernel = _native_waypoint_kernel(engine)
    nodes, gate = trajectory["nodes"], int(trajectory["gate"])
    controls = []
    missed = None
    for start, stop in ((1, gate), (gate + 1, len(nodes) - 1)):
        aim = nodes[stop, :3]
        for index in range(start, stop + 1):
            point = nodes[index : index + 1, :3]
            arrival, traces, commands = kernel(state, point, aim)
            ends = np.asarray(traces["positions_enu"][:, :, -1, :2])
            hit = int(first_entry(ends, point)[0])
            at_gate = int(first_entry(ends, aim[None])[0])
            horizon = ends.shape[1]
            count = min(hit + 1, at_gate + 1, horizon)
            controls.append(np.asarray(commands[0, :count]))
            if min(hit, at_gate) == horizon:
                missed = index
                break
            state = jax.tree.map(lambda leaf: leaf[0], arrival)
            if at_gate <= hit:
                break
        if missed is not None:
            break
    controls = np.concatenate(controls)
    result, trace = verify_replay(
        engine,
        world.initial,
        controls,
        world.task.goal_enu,
        world.task.start_enu,
        world.task.initial_speed,
    )
    if missed is not None:
        result["success"] = False
        result["failures"].append("waypoint_timeout")
    result.update(metrics(trace["positions_enu"], nodes, world.boxes), missed_knot=missed)
    return result, dict(controls=controls, **trace)


def execute(world, trajectory, tracker=DEFAULT_TRACKER):
    if tracker == "rolling_25m":
        nodes = trajectory["nodes"]
        path = nodes[:, :3]
        gate = int(trajectory["gate"])
        result, trace = track_roundtrip(
            world,
            path,
            gate,
            trajectory["time"][-1],
            path[gate],
            path[-1],
            lookahead_m=ROLLING_LOOKAHEAD_M,
        )
        result.update(metrics(trace["positions_enu"], nodes, world.boxes))
        return result, trace
    if tracker == "jitep":
        return execute_jitep(world, trajectory)
    if tracker not in ("dedicated", "lookahead"):
        raise ValueError(f"Unknown tracker {tracker}")
    import jax
    import jax.numpy as jnp
    from algorithms.common.rollout.replay import verify_replay
    from training.commands import decode_commands, project_controls

    native, state = world.engine, world.initial
    nodes, times = trajectory["nodes"], trajectory["time"]
    env = native.env
    cfg = env.config["commands"]
    # Keep a numerical guard inside the strict native replay rate bounds after
    # round-tripping through normalized command coordinates.
    projection = dict(cfg, accel_min=cfg["accel_min"] + 1e-9, accel_max=cfg["accel_max"] - 1e-9)
    dt = native.period
    path = jnp.asarray(nodes[:, :3])
    previous = world.task.initial_speed
    controls = []
    goal_seen, index = False, 0
    position = np.asarray(world.task.start_enu)
    velocity = previous * np.array([np.cos(nodes[0, 4]), np.sin(nodes[0, 4]), 0.0])
    lookahead = jax.jit(guidance)
    length = np.sum(np.linalg.norm(np.diff(nodes[:, :3], axis=0), axis=1))
    time_limit = max(times[-1], length / cfg["speed_min"]) + 3.0

    @jax.jit
    def project(normalized, last_speed):
        control = project_controls(
            normalized[None, None], last_speed[None], projection, dt, world.task.gamma_enabled
        )[0, 0]
        return control, decode_commands(control, cfg)

    for tick in range(int(np.ceil(time_limit / dt))):
        if tracker == "dedicated":
            reference = np.array([np.interp(tick * dt, times, x) for x in nodes.T])
            command = dedicated(reference, position, velocity)
        else:
            command, index = lookahead(position, velocity, path, index)
            command = np.asarray(command)
        roll, gamma, speed = command
        if tracker == "dedicated":
            # The closed-loop airspeed can overshoot a saturated speed command.
            speed = min(speed, cfg["speed_max"] - 0.01)
        normalized = jnp.asarray(
            [
                roll / cfg["roll_max_rad"],
                gamma / (cfg["gamma_max_rad"] if gamma >= 0 else -cfg["gamma_min_rad"]),
                2 * (speed - cfg["speed_min"]) / (cfg["speed_max"] - cfg["speed_min"]) - 1,
            ]
        )
        control, command = project(normalized, jnp.asarray(previous))
        state, trace = native.run(state, command, 1)
        previous = float(command[2])
        controls.append(np.asarray(control))
        position, velocity = (
            np.asarray(trace[key][-1]) for key in ("positions_enu", "velocities_enu")
        )
        if np.linalg.norm(position[:2] - np.asarray(world.task.goal_enu)[:2]) <= 2.0:
            goal_seen = True
        if goal_seen and np.linalg.norm(position[:2] - np.asarray(world.task.start_enu)[:2]) <= 2.0:
            break
    controls = np.array(controls)
    result, trace = verify_replay(
        native,
        world.initial,
        controls,
        world.task.goal_enu,
        world.task.start_enu,
        world.task.initial_speed,
    )
    result.update(metrics(trace["positions_enu"], nodes, world.boxes))
    result["execution_time_limit_s"] = float(time_limit)
    return result, dict(controls=controls, **trace)


def track_roundtrip(world, pos, gate, duration, goal, home, *, lookahead_m=25.0):
    """Track a continuous polyline with rolling lookahead for the SFC-SCP baseline."""
    from algorithms.common.rollout.replay import verify_replay

    if not np.isfinite(lookahead_m) or lookahead_m <= 0:
        raise ValueError("Lookahead distance must be positive and finite")
    native = world.engine
    gates = {gate: np.asarray(goal), len(pos) - 1: np.asarray(home)}
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    limit = native.env.config["commands"]["roll_max_rad"]
    state, obs = world.initial, native.env.observation_one(world.initial)
    index, stop = 0, gate
    controls = []
    for _ in range(int(np.ceil((max(duration, dist[-1] / 10.0) + 3.0) / 0.1))):
        location = np.asarray(obs["positions_enu"])
        velocity = obs["velocities_enu"]
        ahead = pos[index : min(index + 101, stop + 1)]
        index += int(np.argmin(np.linalg.norm(ahead - location, axis=1)))
        target = min(stop, np.searchsorted(dist, dist[index] + lookahead_m))
        aim = pos[target]
        if target == stop:
            aim = gates[stop]
        bank = waypoint_bank_rad(
            np.asarray(aim) - location,
            float(obs["airspeed_m_s"]),
            np.arctan2(velocity[1], velocity[0]),
            limit,
        )
        gamma = np.clip(
            np.arctan2(aim[2] - location[2], lookahead_m), np.deg2rad(-5.0), np.deg2rad(25.0)
        )
        state, trace = native.run(state, np.array([bank, gamma, 15.0]), 1)
        obs = {
            key: np.asarray(trace[key][-1])
            for key in ("positions_enu", "velocities_enu", "airspeed_m_s")
        }
        controls.append([bank / limit, gamma / np.deg2rad(25 if gamma >= 0 else 5), 0.0])
        if np.linalg.norm(obs["positions_enu"][:DIM] - gates[stop][:DIM]) <= 2.0:
            if stop == len(pos) - 1:
                break
            index, stop = gate, len(pos) - 1
    controls = np.array(controls)
    result, trace = verify_replay(
        native, world.initial, controls, goal, home, world.task.initial_speed
    )
    return result, dict(controls=controls, **trace)
