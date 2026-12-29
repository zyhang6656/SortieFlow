import numpy as np
from scipy.optimize import check_grad

from algorithms.a_b_spline import global_planner
from algorithms.a_b_spline.optimizer import Aircraft, Settings
from algorithms.a_b_spline.global_planner import _clearance_cost, plan_global
from algorithms.a_b_spline.distance_grid import DistanceGrid


def test_clearance_cost_penalizes_curve_between_control_points():
    basis = np.array([[0.5, 0.5], [1.0, 0.0]])
    points = np.array([[-5.1, 0.8, 20.0], [6.2, 0.8, 20.0]])
    centers = np.array([[0.0, 0.0, 20.0]])
    half_sizes = np.array([[1.0, 2.0, 2.0]])
    value, _ = _clearance_cost(points, basis, centers, half_sizes, 3.5)
    assert value > 1.0
    error = check_grad(
        lambda x: _clearance_cost(x.reshape(-1, 3), basis, centers, half_sizes, 3.5)[0],
        lambda x: _clearance_cost(x.reshape(-1, 3), basis, centers, half_sizes, 3.5)[1].ravel(),
        points.ravel(),
    )
    assert error < 1e-5


def test_return_spline_starts_at_measured_velocity_and_needs_no_reverse_thrust(monkeypatch):
    grid = DistanceGrid.build([], [220.0, 180.0, 60.0])
    aircraft = Aircraft(
        mass=1.55, drag_parasite=0.00708, drag_induced=0.02978, maximum_thrust_n=17.36
    )
    start, goal = np.array([60.0, 0.0, 30.0]), np.array([-65.0, 0.0, 30.0])
    thresholds = set()

    def clearance_cost(points, basis, centers, half_sizes, required):
        thresholds.add(required)
        return _clearance_cost(points, basis, centers, half_sizes, required)

    monkeypatch.setattr(global_planner, "_clearance_cost", clearance_cost)
    trajectory = plan_global(
        grid, start, goal, 0.0, 0.0, 15.9, aircraft, Settings(), returning=True
    )
    np.testing.assert_allclose(trajectory.spline(0.0, 1), [15.9, 0.0, 0.0], atol=1e-9)
    assert thresholds == {3.0}
    assert not trajectory.diagnostics["failures"]
    assert trajectory.diagnostics["min_thrust_n"] >= 0.0


def test_time_scale_change_keeps_the_departure_velocity(monkeypatch):
    grid = DistanceGrid.build([], [160.0, 100.0, 60.0])
    route = np.array([[-50.0, 0.0, 30.0], [50.0, 0.0, 30.0]])
    aircraft = Aircraft(mass=1.55)
    original_audit = global_planner._audit

    def audit(spline, grid, aircraft, settings):
        result = original_audit(spline, grid, aircraft, settings)
        if np.isclose(spline.t[-1], 100.0 / 15.0):
            result["failures"].append("force_alternative_scale")
        return result

    monkeypatch.setattr(global_planner, "_audit", audit)
    monkeypatch.setattr(global_planner, "_reallocate", lambda *args: (1.0, 1.005))
    trajectory = global_planner._solve_route(
        grid, route, 0.0, 0.0, 15.0, aircraft, Settings(), np.inf, {"wall_s": 0.0}
    )
    assert not trajectory.diagnostics["failures"]
    assert trajectory.diagnostics["time_scale"] == 1.005
    np.testing.assert_allclose(trajectory.spline(0.0, 1), [15.0, 0.0, 0.0], atol=1e-9)
