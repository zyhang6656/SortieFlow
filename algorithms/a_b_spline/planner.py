"""Round-trip benchmark adapter for the CJA B-spline planner."""

from time import perf_counter

import numpy as np
from algorithms.common.constraints.task_gate import DIM

from algorithms.common.search.geometry import segments_clear
from algorithms.a_b_spline.optimizer import Settings
from algorithms.a_b_spline.global_planner import plan_global
from algorithms.a_b_spline.distance_grid import DistanceGrid, PlanningFailure, check_deadline


GOAL_RADIUS_M = 2.0


def _record_trajectory(segment, prefix, artifacts):
    times = np.linspace(0.0, segment.duration, int(np.ceil(segment.duration / 0.1)) + 1)
    for key, value in dict(
        time_s=times,
        states=segment.evaluate(times),
        route=segment.route,
        initial_control_points=segment.initial_points,
        optimized_control_points=segment.optimized_points,
        refined_control_points=segment.spline.c,
        knots_s=segment.spline.t,
    ).items():
        artifacts[f"{prefix}_{key}"] = value


def _summary(legs, planning_s, grid_s, reached_gates, failure, stage, end_s):
    return dict(
        status="failed" if failure else "complete",
        stage=stage,
        reason=failure,
        wall_s=planning_s,
        esdf_wall_s=grid_s,
        execution_wall_s=end_s,
        planned_legs=sum(leg["status"] == "complete" for leg in legs),
        reached_gates=reached_gates,
        legs=legs,
    )


def _track(engine, native_state, segment, goal, previous_speed, controls):
    from algorithms.a_b_spline.aircraft import observe
    from algorithms.a_b_spline.command_tracking import _command_encoder, tracking_command

    encode = _command_encoder(engine)
    actual = observe(engine, native_state)
    dt = engine.period
    steps = int(np.ceil(segment.duration / dt))
    times = np.minimum(np.arange(steps + 3) * dt, segment.duration)
    references = segment.evaluate(times)
    for tick in range(steps + 10):
        reference = references[tick].copy() if tick < steps else references[-1].copy()
        ahead = references[min(tick + 2, len(references) - 1)]
        reference[7] = ahead[7]
        if tick >= steps:
            heading, gamma = reference[4:6]
            travel = (tick * dt - segment.duration) * reference[3]
            reference[:3] += travel * np.array(
                [np.cos(gamma) * np.cos(heading), np.cos(gamma) * np.sin(heading), np.sin(gamma)]
            )
            reference[7] = 0.0
        control, command = encode(*tracking_command(reference, actual), float(previous_speed))
        native_state, trace = engine.run(native_state, command, 1)
        controls.append(np.asarray(control))
        previous_speed = float(command[2])
        actual = observe(engine, native_state)
        positions = np.asarray(trace["positions_enu"])
        if np.any(np.asarray(trace["contact_count"])) or not segments_clear(
            positions, engine.obstacles, engine.bounds, 3.0
        ):
            return native_state, actual, previous_speed, "executed_clearance_or_contact"
        if np.linalg.norm(actual[:DIM] - goal[:DIM]) <= GOAL_RADIUS_M:
            return native_state, actual, previous_speed, None
    return native_state, actual, previous_speed, "gate_not_reached"


def run_round_trip(
    boxes,
    bounds,
    start,
    goal,
    heading,
    speed,
    aircraft,
    *,
    world=None,
    settings=Settings(),
    budget_s=300.0,
    progress=None,
):
    """Plan each leg from the continuous departure state and optionally execute it in MJX."""
    started = perf_counter()
    grid = DistanceGrid.build(boxes, bounds, settings.resolution_m)
    grid_s = perf_counter() - started
    planning_s, tracking_s = grid_s, 0.0
    legs, controls, artifacts = [], [], {}
    actual = np.r_[start, speed, heading, 0.0, 0.0, 0.0, 0.0]
    state = world.initial if world is not None else None
    if world is not None:
        from algorithms.a_b_spline.aircraft import observe

        actual = observe(world.engine, state)
    previous_speed = speed
    gate = 0
    failure, stage = None, "round_trip"
    for name, target in (("outbound", goal), ("inbound", start)):
        leg_started = perf_counter()
        deadline = leg_started + budget_s - planning_s
        try:
            check_deadline(deadline, "initialization")
            segment = plan_global(
                grid,
                actual[:3],
                target,
                actual[4],
                actual[5],
                actual[3],
                aircraft,
                settings,
                returning=name == "inbound",
                deadline=deadline,
            )
        except PlanningFailure as error:
            failure, stage = str(error), error.stage
            legs.append(
                dict(leg=name, status="failed", stage=stage, reason=failure, **error.details)
            )
        else:
            _record_trajectory(segment, name, artifacts)
            rejected = segment.diagnostics["failures"]
            if rejected:
                stage, failure = "audit", ", ".join(rejected)
            legs.append(
                dict(
                    leg=name,
                    status="failed" if rejected else "complete",
                    stage_wall_s=segment.stage_wall_s,
                    duration_s=segment.duration,
                    diagnostics=segment.diagnostics,
                )
            )
        elapsed = perf_counter() - leg_started
        planning_s += elapsed
        legs[-1]["wall_s"] = elapsed
        if progress:
            progress(
                f"{name} {legs[-1]['status']} in {elapsed:.3f} s"
                + (f" ({failure})" if failure else "")
            )
        if failure:
            break
        if world is None:
            actual = segment.evaluate([segment.duration])[0]
        else:
            tracking_started = perf_counter()
            state, actual, previous_speed, failure = _track(
                world.engine, state, segment, target, previous_speed, controls
            )
            tracking_s += perf_counter() - tracking_started
            if failure:
                stage = "tracking"
                break
        gate += 1

    replay = None
    if controls:
        from algorithms.common.rollout.replay import verify_replay

        artifacts["controls"] = np.asarray(controls)
        replay, trace = verify_replay(
            world.engine, world.initial, artifacts["controls"], goal, start, speed
        )
        artifacts.update(trace)
    return (
        _summary(
            legs,
            planning_s,
            grid_s,
            gate if world is not None else None,
            failure,
            stage,
            tracking_s,
        ),
        replay,
        artifacts,
    )
