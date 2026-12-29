"""SAS*+JITEP waypoint candidates and final route validation."""

import numpy as np

from algorithms.common.search.geometry import segments_clear
from algorithms.common.search.sas import goal_angles, successors
from .search import horizontal, length
from algorithms.common.search.roundtrip import _join


def sas_waypoints(engine, settings, feature, target):
    position = feature[:3]
    # Keep SAS yaw enumeration horizontal; attach altitude after checking
    # bearing admissibility, since the level SAS grid has climb_max_rad=0.
    level_goal = np.r_[target[:2], position[2]]
    points = [p for p, _ in successors(position, feature[4], level_goal, settings)]
    if (
        settings.allow_short_terminal
        and 2.0 < horizontal(position, target) <= settings.step_m
        and goal_angles(position, feature[4], level_goal, settings)[2]
    ):
        points.insert(0, level_goal)
    points = [np.r_[point[:2], target[2]] for point in points]
    return [
        point
        for point in points
        if segments_clear(
            np.stack((position, point)), engine.obstacles, engine.bounds, settings.margin_m
        )
    ]


def finish_at_home(engine, initial, edges, split):
    from algorithms.common.constraints.edge_validation import validate_native_trace

    trajectory = _join(edges)
    controls = np.concatenate([edge["controls"] for edge in edges])
    validation = validate_native_trace(
        trajectory,
        controls,
        dt_s=engine.period,
        previous_speed=float(engine.features(initial)[3]),
        obstacles=engine.obstacles,
        bounds=engine.bounds,
    )
    if not validation.valid:
        return None
    return dict(
        status="complete",
        trajectory=trajectory,
        controls=controls,
        split=split,
        arrival=len(controls),
        length_m=length(edges),
        outbound_m=length(edges[:split]),
        return_m=length(edges[split:]),
    )
