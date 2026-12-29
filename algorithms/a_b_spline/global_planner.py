"""Global CJA planner with curve-level clearance and longitudinal feasibility repair."""

from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline

from algorithms.a_b_spline.optimizer import (
    Trajectory,
    _audit,
    _curvature_cost,
    _derivative_matrices,
    _knots,
    _longitudinal_cost,
    _norm_bounds,
    _optimize,
    _reallocate,
    _spatial_cost,
)
from algorithms.a_b_spline.distance_grid import PlanningFailure, check_deadline, search_route


SEARCH_BANK_FRACTIONS = (0.90, 0.98, 0.90)
SEARCH_WEIGHTS = (1.85, 2.5, 2.5)
SEARCH_STRIDE_FACTORS = (1.0, 1.0, 0.75)
INITIAL_CLEARANCE_WEIGHT = 600.0
INITIAL_LONGITUDINAL_WEIGHT = 1200.0


def _clearance_cost(points, basis, centers, half_sizes, required):
    if not len(centers):
        return 0.0, np.zeros_like(points)
    position = basis @ points
    delta = position[:, None, :] - centers
    separation = abs(delta) - half_sizes
    axis = separation.argmax(axis=2)
    active_delta = np.take_along_axis(delta, axis[..., None], axis=2).squeeze(2)
    deficit = np.maximum(required - separation.max(axis=2), 0.0)
    derivative = -2.0 * deficit * np.sign(active_delta)
    gradient = np.column_stack([np.sum(derivative * (axis == i), axis=1) for i in range(3)])
    return float(np.sum(deficit**2)), basis.T @ gradient


def _route_candidates(
    grid, start, goal, heading, gamma, speed, aircraft, settings, returning, deadline
):
    limits = aircraft.limits
    # The original radius remains the first attempt for forward departures.
    passes = list(zip(SEARCH_BANK_FRACTIONS, SEARCH_WEIGHTS, SEARCH_STRIDE_FACTORS))
    if not returning:
        passes.insert(0, (0.75, settings.search_heuristic_weight, 1.0))
    failures = []
    for number, (bank_fraction, weight, stride_factor) in enumerate(passes):
        bank = bank_fraction * limits.roll_max_rad
        radius = max(limits.minimum_turn_radius_m, speed**2 / (aircraft.gravity * np.tan(bank)))
        kwargs = dict(
            margin=settings.clearance_m,
            stride=stride_factor * settings.search_stride_m,
            heuristic_weight=weight,
            max_expansions=settings.max_expansions,
            deadline=deadline,
        )
        started = perf_counter()
        try:
            route = search_route(
                grid,
                start,
                goal,
                heading,
                gamma,
                (limits.flight_path_min_rad, limits.flight_path_max_rad),
                radius,
                **kwargs,
            )
        except PlanningFailure as error:
            if str(error) == "planning_budget_exhausted":
                raise
            failures.append(
                dict(
                    attempt=number + 1,
                    bank_deg=float(np.rad2deg(bank)),
                    stride_m=kwargs["stride"],
                    reason=str(error),
                    **error.details,
                )
            )
        else:
            yield (
                route,
                dict(
                    attempt=number + 1,
                    bank_deg=float(np.rad2deg(bank)),
                    stride_m=kwargs["stride"],
                    wall_s=perf_counter() - started,
                    prior_search_failures=failures.copy(),
                ),
            )
    if len(failures) == len(passes):
        raise PlanningFailure("initialization", failures[-1]["reason"], search_attempts=failures)


def _solve_route(grid, route, heading, gamma, speed, aircraft, settings, deadline, search):
    started = perf_counter()
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    spans = max(3, int(np.ceil(distance[-1] / settings.control_spacing_m)))
    interval = distance[-1] / (spans * speed)
    knots = _knots(spans + 3, interval)
    basis = BSpline(knots, np.eye(spans + 3), 3)
    greville = (knots[1:-3] + knots[2:-2] + knots[3:-1]) / 3.0
    seed = np.column_stack([np.interp(greville * speed, distance, values) for values in route.T])
    direction = np.array(
        [np.cos(gamma) * np.cos(heading), np.cos(gamma) * np.sin(heading), np.sin(gamma)]
    )
    seed[1] = seed[0] + speed * interval * direction / 3.0
    sample = np.linspace(0.0, knots[-1], 4 * spans + 1)
    b, dv, da = basis(sample), basis(sample, 1), basis(sample, 2)
    derivatives = _derivative_matrices(knots, len(seed))
    limits = aircraft.limits
    centers, half = grid.boxes[:, :3], grid.boxes[:, 3:]
    stage_wall = dict(initialization=search["wall_s"] + perf_counter() - started)
    points = seed
    attempts = []
    best = None
    for strength in (1.0, 4.0):
        started = perf_counter()

        def feasibility(values):
            # Audit checks every building; restrict optimization to buildings
            # near this route to keep the dense sample gradients small.
            clear, clear_grad = _clearance_cost(
                values, b, near_centers, near_half, settings.clearance_m
            )
            thrust, thrust_grad = _longitudinal_cost(
                values, dv, da, aircraft, settings.thrust_reserve_m_s2
            )
            velocity, speed_grad = _norm_bounds(
                dv @ values, limits.speed_min_m_s + 0.25, limits.speed_max_m_s - 0.25
            )
            return (
                strength
                * (
                    INITIAL_CLEARANCE_WEIGHT * clear
                    + INITIAL_LONGITUDINAL_WEIGHT * thrust
                    + 250.0 * velocity
                ),
                strength
                * (
                    INITIAL_CLEARANCE_WEIGHT * clear_grad
                    + INITIAL_LONGITUDINAL_WEIGHT * thrust_grad
                    + 250.0 * (dv.T @ speed_grad)
                ),
            )

        gap = np.abs((b @ points)[:, None, :] - centers) - half
        near = np.any(np.max(gap, axis=2) <= 16.0, axis=0)
        near_centers, near_half = centers[near], half[near]

        def spatial(values):
            value, gradient = _spatial_cost(values, derivatives, grid, limits, settings)
            penalty, penalty_gradient = feasibility(values)
            return value + penalty, gradient + penalty_gradient

        optimized, spatial_info = _optimize(
            points, spatial, grid, deadline, "optimization", settings
        )
        stage_wall["optimization"] = stage_wall.get("optimization", 0.0) + perf_counter() - started

        started = perf_counter()
        tangent = np.diff(optimized, axis=0, append=optimized[-1:])
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)

        def curvature(values):
            value, gradient = _curvature_cost(
                values, optimized, tangent, dv, da, aircraft, settings
            )
            penalty, penalty_gradient = feasibility(values)
            return value + penalty, gradient + penalty_gradient

        refined, curvature_info = _optimize(
            optimized, curvature, grid, deadline, "curvature", settings
        )
        stage_wall["curvature"] = stage_wall.get("curvature", 0.0) + perf_counter() - started

        started = perf_counter()
        # Keep the measured departure derivative through any clock change by
        # moving the second control point proportionately to the knot interval.
        ratio, scale = _reallocate(refined, knots, sample, aircraft, settings, deadline)
        candidates = [1.0] if scale == 1.0 else [1.0, scale]
        for candidate in candidates:
            check_deadline(deadline, "audit")
            controls = refined.copy()
            controls[1] = controls[0] + candidate * (controls[1] - controls[0])
            spline = BSpline(knots * candidate, controls, 3)
            audit = _audit(spline, grid, aircraft, settings)
            if audit["min_thrust_n"] < 0.0 and "thrust_and_load" not in audit["failures"]:
                audit["failures"].append("thrust_and_load")
            attempts.append(
                dict(weight_multiplier=strength, time_scale=candidate, failures=audit["failures"])
            )
            audit.update(
                time_scale=candidate,
                reallocation_violation_ratio=ratio,
                optimization=spatial_info,
                curvature=curvature_info,
                search=search,
                repair_attempts=list(attempts),
            )
            if best is None or len(audit["failures"]) < len(best[1]["failures"]):
                best = spline, audit, optimized
            if not audit["failures"]:
                best = spline, audit, optimized
                break
        stage_wall["time_reallocation"] = (
            stage_wall.get("time_reallocation", 0.0) + perf_counter() - started
        )
        if not best[1]["failures"]:
            break
        points = refined
    check_deadline(deadline, "audit")
    return Trajectory(best[0], route, seed, best[2], aircraft, stage_wall, best[1])


def plan_global(
    grid,
    start,
    goal,
    heading,
    gamma,
    speed,
    aircraft,
    settings,
    *,
    returning=False,
    deadline=np.inf,
):
    """Try bank-limited route seeds and keep only fully audited trajectories."""
    best = None
    for route, search in _route_candidates(
        grid, start, goal, heading, gamma, speed, aircraft, settings, returning, deadline
    ):
        result = _solve_route(
            grid, route, heading, gamma, speed, aircraft, settings, deadline, search
        )
        if not result.diagnostics["failures"]:
            return result
        if best is None or len(result.diagnostics["failures"]) < len(best.diagnostics["failures"]):
            best = result
    return best
