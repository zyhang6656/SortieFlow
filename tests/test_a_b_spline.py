import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import check_grad

from algorithms.common.search.geometry import segments_clear
from algorithms.a_b_spline.optimizer import (
    Aircraft,
    Settings,
    _audit,
    _curvature_cost,
    _derivative_matrices,
    _knots,
    _longitudinal_cost,
    _spatial_cost,
    flatness,
    plan,
)
from algorithms.a_b_spline.distance_grid import DistanceGrid, search_route


def test_voxel_esdf_sign_gradient_and_turn_limited_seed():
    bounds = np.array([140.0, 100.0, 50.0])
    grid = DistanceGrid.build([[0.0, 0.0, 20.0, 6.0, 7.0, 12.0]], bounds, (2.0, 2.0, 1.0))
    distances, _ = grid.sample([[0.0, 0.0, 20.0], [14.0, 0.0, 20.0]])
    assert distances[0] < 0.0 < distances[1]
    point = np.array([13.4, 3.3, 20.6])
    assert (
        check_grad(
            lambda x: grid.sample(x[None])[0][0], lambda x: grid.sample(x[None])[1][0], point
        )
        < 1e-5
    )
    route = search_route(
        grid,
        [-55.0, 0.0, 20.0],
        [55.0, 0.0, 20.0],
        0.0,
        0.0,
        (-0.08, 0.3),
        23.0,
        margin=4.5,
        stride=16.0,
    )
    edges = np.diff(route, axis=0)
    headings = np.r_[0.0, np.arctan2(edges[:, 1], edges[:, 0])]
    turns = np.arctan2(np.sin(np.diff(headings)), np.cos(np.diff(headings)))
    assert np.max(np.abs(turns)) <= 16.0 / 23.0 + 1e-7
    assert np.max(np.abs(route[:, 1])) > 11.0
    np.testing.assert_array_equal(route[[0, -1]], [[-55.0, 0.0, 20.0], [55.0, 0.0, 20.0]])


def test_flatness_level_turn_uses_native_bank_sign():
    speed = 15.0
    radius = 25.0
    aircraft = Aircraft(mass=2.0)
    reference, load = flatness(
        np.zeros((1, 3)), [[speed, 0.0, 0.0]], [[0.0, speed**2 / radius, 0.0]], aircraft
    )
    bank = np.arctan(speed**2 / (radius * aircraft.gravity))
    np.testing.assert_allclose(reference[0, 7], -bank)
    np.testing.assert_allclose(load, [1.0 / np.cos(bank)])
    assert reference[0, 8] > 0.0


def test_full_three_stage_plan_preserves_endpoints_and_forward_heading():
    grid = DistanceGrid.build([], [160.0, 90.0, 55.0], (2.0, 2.0, 1.0))
    start, goal = np.array([-50.0, 0.0, 20.0]), np.array([50.0, 0.0, 20.0])
    result = plan(grid, start, goal, 0.0, 0.0, 15.0, Aircraft(mass=2.0), Settings())
    reference = result.evaluate([0.0, result.duration])
    np.testing.assert_allclose(reference[:, :3], [start, goal], atol=1e-9)
    assert abs(reference[0, 4]) < 1e-9
    assert result.diagnostics["clear"]
    assert (
        10.0 <= result.diagnostics["min_speed_m_s"] <= result.diagnostics["max_speed_m_s"] <= 20.0
    )
    assert tuple(result.stage_wall_s) == (
        "initialization",
        "optimization",
        "time_reallocation",
        "curvature",
    )


def test_objective_gradients_match_finite_differences():
    settings = Settings()
    aircraft = Aircraft(mass=2.0)
    knots = _knots(7, 0.5)
    basis = BSpline(knots, np.eye(7), 3)
    times = np.linspace(0.0, knots[-1], 9)
    dv, da = basis(times, 1), basis(times, 2)
    grid = DistanceGrid.build([[0.0, 1.0, 18.0, 4.0, 5.0, 8.0]], [160.0, 100.0, 60.0])
    points = np.array(
        [
            [-18.2, 1.1, 20.3],
            [-15.3, 2.1, 20.2],
            [-11.3, 6.2, 21.1],
            [-6.3, 9.3, 21.2],
            [1.3, 10.2, 21.6],
            [7.2, 8.3, 22.1],
            [10.2, 7.2, 22.2],
        ]
    )
    tangent = np.tile([1.0, 0.0, 0.0], (len(points), 1))
    derivatives = _derivative_matrices(knots, len(points))
    objectives = [
        lambda p: _spatial_cost(p, derivatives, grid, aircraft.limits, settings),
        lambda p: _longitudinal_cost(p, dv, da, aircraft),
        lambda p: _curvature_cost(p, points + 0.1, tangent, dv, da, aircraft, settings),
    ]
    for objective in objectives:
        error = check_grad(
            lambda x: objective(x.reshape(points.shape))[0],
            lambda x: objective(x.reshape(points.shape))[1].ravel(),
            points.ravel(),
        )
        gradient_size = np.linalg.norm(objective(points)[1])
        assert error / max(1.0, gradient_size) < 1e-3


def test_clearance_audit_detects_cubic_collision_between_output_samples():
    times = np.linspace(0.0, 0.2, 6)
    spline = make_interp_spline(
        times, np.column_stack((15.0 * times, 0.5 * (times - 0.02) ** 2, np.full(6, 20.0)))
    )
    grid = DistanceGrid.build([[0.3, -5.0, 20.0, 0.3, 2.0001, 2.0]], [100.0, 100.0, 50.0])
    audit = _audit(spline, grid, Aircraft(mass=2.0), Settings())
    assert not audit["clear"]


def test_astar_edges_respect_true_clearance_between_voxel_centers():
    grid = DistanceGrid.build([[0.0, 0.0, 20.0, 6.0, 6.97, 12.0]], [140.0, 100.0, 50.0])
    route = search_route(
        grid,
        [-55.0, 9.05, 20.0],
        [55.0, 9.05, 20.0],
        0.0,
        0.0,
        (-0.08, 0.3),
        23.0,
        margin=3.0,
        stride=16.0,
    )
    obstacles = dict(centers=grid.boxes[:, :3], half_sizes=grid.boxes[:, 3:], mask=[True])
    assert segments_clear(route, obstacles, grid.bounds, 3.0)
