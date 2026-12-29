from types import SimpleNamespace

import numpy as np

from algorithms.sas_jitep import search as roundtrip
from algorithms.common.search.sas import SASSettings


def test_roundtrip_custom_waypoints_keep_actual_arrival_state_and_phase():
    initial = np.array([0.0, 0.0, 30.0, 15.0, 0.0, 0.0, 0.0, 0.0, 99.0])
    goal = np.array([45.0, 0.0, 30.0])
    visits = []

    class Engine:
        env = SimpleNamespace(config={"commands": {"roll_max_rad": np.deg2rad(50.0)}})
        period = 0.1

        def features(self, state):
            return state[:-1]

    def waypoints(position_and_state, target):
        return [target]

    def shooter(engine, node, target, deadline):
        def connect(point):
            visits.append((node.returning, node.state[-1]))
            actual = node.state.copy()
            actual[:3] = point
            actual[2] += 0.1
            actual[-1] += 1
            edge = dict(trace={"positions_enu": np.stack([node.feature[:3], actual[:3]])})
            return dict(valid=True, state=actual, edges=[edge])

        return SimpleNamespace(prepare=lambda points: None, connect=connect)

    def finish(engine, initial_state, reached, edges, split):
        return dict(status="complete", arrival_state=reached, split=split)

    result = roundtrip.joint_search(
        Engine(),
        initial,
        goal,
        seconds=1.0,
        max_length_m=3000.0,
        shooter_factory=shooter,
        waypoint_candidates=waypoints,
        finish_route=finish,
    )

    assert result["status"] == "complete"
    assert result["split"] == 1
    assert visits == [(False, 99.0), (True, 100.0)]
    np.testing.assert_allclose(result["arrival_state"][:3], [0.0, 0.0, 30.1])


def test_sas_roundtrip_waypoints_use_target_altitude_with_short_goal_gate():
    from algorithms.sas_jitep.primitives import sas_waypoints

    obstacles = dict(mask=np.zeros(0, bool), half_sizes=np.zeros((0, 3)), centers=np.zeros((0, 3)))
    engine = SimpleNamespace(obstacles=obstacles, bounds=np.array([200.0, 200.0, 120.0]))
    current = np.array([0.0, 0.0, 30.1, 15.0, 0.0, 0.0, 0.0, 0.0])
    target = np.array([25.0, 0.0, 30.0])
    points = sas_waypoints(engine, SASSettings(), current, target)

    np.testing.assert_array_equal(points[0], target)
    assert all(point[2] == target[2] for point in points)

