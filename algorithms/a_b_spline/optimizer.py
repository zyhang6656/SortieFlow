"""The three-stage fixed-wing B-spline planner of Du et al., CJA 39(8), 104108."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize, nnls

from dynamics.reference import GRAVITY
from algorithms.common.constraints.limits import FixedWingPlanningConstraints

from algorithms.common.search.geometry import segments_clear
from algorithms.a_b_spline.distance_grid import PlanningFailure, check_deadline, search_route


@dataclass(frozen=True)
class Settings:
    resolution_m: tuple = (2.0, 2.0, 1.0)
    clearance_m: float = 3.0
    safety_radius_m: float = 6.0
    search_stride_m: float = 16.0
    search_heuristic_weight: float = 1.45
    control_spacing_m: float = 7.0
    max_expansions: int = 30000
    max_iterations: int = 500
    speed_weight: float = 5.0
    acceleration_weight: float = 1.0
    longitudinal_weight: float = 10.0
    thrust_reserve_m_s2: float = 0.25
    smoothness_weight: float = 5.0
    bound_weight: float = 10.0
    collision_weight: float = 200.0
    curvature_weight: float = 30.0
    fitness_weight: float = 30.0
    tangential_axis: float = 5.0
    radial_axis: float = 1.0
    optimizer_tolerance: float = 0.001
    time_scales: tuple = (0.70, 1.50, 0.025)
    audit_period_s: float = 0.04


@dataclass(frozen=True)
class Aircraft:
    mass: float
    limits: FixedWingPlanningConstraints = FixedWingPlanningConstraints()
    drag_parasite: float = 0.018
    drag_induced: float = 0.018
    maximum_thrust_n: float = 20.0
    maximum_load: float = 1.75
    gravity: float = -GRAVITY[2]

    @classmethod
    def from_airframe(cls, model, commands):
        """Fit the paper's parabolic drag polar to the repository's calibrated airframe."""
        speeds = np.broadcast_to(model.speeds[:, None], (len(model.speeds), 9))
        alpha = np.broadcast_to(np.linspace(model.lower[3], model.upper[3], 9), speeds.shape)
        lift = model.lift(speeds, alpha)
        design = np.column_stack(((speeds**2).ravel(), ((lift / speeds) ** 2).ravel()))
        drag_polar, _ = nnls(design, model.drag(speeds, alpha).ravel())
        limits = FixedWingPlanningConstraints(
            speed_min_m_s=commands["speed_min"],
            speed_max_m_s=commands["speed_max"],
            accel_min_m_s2=commands["accel_min"],
            accel_max_m_s2=commands["accel_max"],
            flight_path_min_rad=model.lower[2],
            flight_path_max_rad=model.upper[2],
            roll_max_rad=commands["roll_max_rad"],
            minimum_turn_radius_m=model.minimum_turn_radius,
        )
        return cls(
            model.mass, limits, *drag_polar, model.upper[-1], model.max_load_factor, model.gravity
        )


def flatness(position, velocity, acceleration, aircraft):
    """Recover coordinated-flight speed, angles, thrust and load via Eq. (2)."""
    velocity, acceleration = np.asarray(velocity), np.asarray(acceleration)
    x, y, z = velocity.T
    horizontal = np.hypot(x, y)
    speed = np.linalg.norm(velocity, axis=1)
    heading, gamma = np.arctan2(y, x), np.arctan2(z, horizontal)
    sine, cosine = np.sin(heading), np.cos(heading)
    sg, cg = np.sin(gamma), np.cos(gamma)
    ax, ay, az = acceleration.T
    forward = ax * cosine + ay * sine
    tangential = forward * cg + az * sg
    lateral = -ax * sine + ay * cosine
    normal = -forward * sg + az * cg + aircraft.gravity * cg
    # In the MJX ENU interface, positive roll decreases ENU course.
    bank = np.arctan2(-lateral, normal)
    lift = aircraft.mass * np.hypot(lateral, normal)
    drag = (
        aircraft.drag_parasite * speed**2
        + aircraft.drag_induced * (lift / np.maximum(speed, 1e-8)) ** 2
    )
    thrust = drag + aircraft.mass * (tangential + aircraft.gravity * sg)
    states = np.column_stack((position, speed, heading, gamma, np.zeros_like(speed), bank, thrust))
    return states, lift / (aircraft.mass * aircraft.gravity)


def _knots(count, interval):
    spans = count - 3
    return np.r_[np.zeros(3), np.arange(spans + 1) * interval, np.full(3, spans * interval)]


def _derivative_matrices(knots, count):
    matrix = np.eye(count)
    out = []
    for degree in (3, 2, 1):
        scale = degree / (knots[degree + 1 : -1] - knots[1 : -degree - 1])
        matrix = np.diff(matrix, axis=0) * scale[:, None]
        knots = knots[1:-1]
        out.append(matrix)
    return out


def _norm_bounds(values, low, high):
    norms = np.linalg.norm(values, axis=1)
    error = norms - np.clip(norms, low, high)
    gradient = (2.0 * error / np.maximum(norms, 1e-12))[:, None] * values
    return error @ error, gradient


def _longitudinal_cost(points, dv, da, aircraft, thrust_reserve=0.0):
    """Soft bound on native longitudinal acceleration and the unpowered descent limit."""
    velocity, acceleration = dv @ points, da @ points
    speed = np.maximum(np.linalg.norm(velocity, axis=1), 1e-8)
    unit = velocity / speed[:, None]
    along = np.sum(acceleration * unit, axis=1)
    force_acceleration = acceleration + np.array([0.0, 0.0, aircraft.gravity])
    along_force = np.sum(force_acceleration * unit, axis=1)
    normal = force_acceleration - along_force[:, None] * unit
    normal_sq = np.sum(normal**2, axis=1)
    drag_c = aircraft.drag_induced * aircraft.mass**2
    drag = aircraft.drag_parasite * speed**2 + drag_c * normal_sq / speed**2
    throttle_acceleration = along_force + drag / aircraft.mass

    limits = aircraft.limits
    accel_error = along - np.clip(along, limits.accel_min_m_s2, limits.accel_max_m_s2)
    thrust_error = throttle_acceleration - np.clip(
        throttle_acceleration, thrust_reserve, aircraft.maximum_thrust_n / aircraft.mass
    )
    accel_dv = (acceleration - along[:, None] * unit) / speed[:, None]
    drag_dv = 2.0 * aircraft.drag_parasite * velocity - 2.0 * drag_c * (
        along_force[:, None] * normal / speed[:, None] ** 3
        + normal_sq[:, None] * velocity / speed[:, None] ** 4
    )
    thrust_dv = normal / speed[:, None] + drag_dv / aircraft.mass
    thrust_da = unit + 2.0 * drag_c * normal / (aircraft.mass * speed[:, None] ** 2)
    value = accel_error @ accel_error + thrust_error @ thrust_error
    gradient = dv.T @ (
        accel_error[:, None] * accel_dv + thrust_error[:, None] * thrust_dv
    ) + da.T @ (accel_error[:, None] * unit + thrust_error[:, None] * thrust_da)
    return value, 2.0 * gradient


def _spatial_cost(points, derivatives, grid, limits, settings):
    velocity, acceleration, jerk = (matrix @ points for matrix in derivatives)
    dv, da, dj = derivatives
    smoothness = np.sum(acceleration**2) + np.sum(jerk**2)
    smoothness_gradient = 2.0 * (da.T @ acceleration + dj.T @ jerk)
    speed, speed_gradient = _norm_bounds(velocity, limits.speed_min_m_s, limits.speed_max_m_s)
    accel, accel_gradient = _norm_bounds(acceleration, 0.0, limits.accel_max_m_s2)
    bound = settings.speed_weight * speed + settings.acceleration_weight * accel
    bound_gradient = (
        settings.speed_weight * dv.T @ speed_gradient
        + settings.acceleration_weight * da.T @ accel_gradient
    )
    esdf, esdf_gradient = grid.sample(points)
    radius = settings.safety_radius_m
    deficit = np.maximum(radius - esdf, 0.0)
    inside = np.maximum(deficit - radius, 0.0)
    outside = np.minimum(deficit, radius)
    collision = outside**3 + 3.0 * radius * inside * (inside + radius)
    slope = 3.0 * outside**2 + 3.0 * radius * inside * 2.0
    value = (
        settings.smoothness_weight * smoothness
        + settings.bound_weight * bound
        + settings.collision_weight * collision.sum()
    )
    gradient = (
        settings.smoothness_weight * smoothness_gradient
        + settings.bound_weight * bound_gradient
        - settings.collision_weight * slope[:, None] * esdf_gradient
    )
    return value, gradient


def _curvature_cost(points, reference, tangent, dv, da, aircraft, settings):
    velocity, acceleration = dv @ points, da @ points
    cross = np.cross(velocity, acceleration)
    cross_norm = np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(cross_norm[:, None], 1e-12)
    speed_sq = np.maximum(np.sum(velocity**2, axis=1), 1e-10)
    denominator = speed_sq**1.5
    curvature = cross_norm / denominator
    bank_limit = aircraft.gravity * np.tan(aircraft.limits.roll_max_rad) / speed_sq
    radius_limit = 1.0 / aircraft.limits.minimum_turn_radius_m
    limit = np.minimum(bank_limit, radius_limit)
    excess = np.maximum(curvature - limit, 0.0)
    scale = np.where(bank_limit < radius_limit, 2.0 * limit, 0.0) - 3.0 * curvature
    dvelocity = (
        np.cross(acceleration, unit) / denominator[:, None] + (scale / speed_sq)[:, None] * velocity
    )
    dacceleration = np.cross(unit, velocity) / denominator[:, None]
    active = (excess > 0.0)[:, None]
    curvature_gradient = dv.T @ (active * dvelocity) + da.T @ (active * dacceleration)
    displacement = points - reference
    along = np.sum(displacement * tangent, axis=1)[:, None] * tangent
    weighted = (
        along / settings.tangential_axis**2 + (displacement - along) / settings.radial_axis**2
    )
    value = settings.curvature_weight * excess.sum() + settings.fitness_weight * np.sum(
        displacement * weighted
    )
    return (
        value,
        settings.curvature_weight * curvature_gradient + 2.0 * settings.fitness_weight * weighted,
    )


def _optimize(seed, objective, grid, deadline, stage, settings):
    points = seed.copy()
    low, high = grid.origin + settings.clearance_m, grid.origin + grid.bounds - settings.clearance_m
    bounds = list(zip(low, high)) * (len(points) - 3)
    check_deadline(deadline, stage)
    _, initial_gradient = objective(points)
    # Scale the first L-BFGS-B step to the waypoint units. Derivative-control
    # penalties can otherwise project that step across the whole map.
    scale = max(1.0, np.abs(initial_gradient[2:-1]).max())

    def evaluate(x):
        check_deadline(deadline, stage)
        points[2:-1] = x.reshape(-1, 3)
        cost, gradient = objective(points)
        return cost / scale, gradient[2:-1].ravel() / scale

    result = minimize(
        evaluate,
        points[2:-1].ravel().copy(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(
            maxiter=settings.max_iterations,
            maxls=40,
            ftol=settings.optimizer_tolerance * 0.001,
            gtol=settings.optimizer_tolerance / scale,
        ),
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise PlanningFailure(stage, "nonfinite_optimizer_result")
    points[2:-1] = result.x.reshape(-1, 3)
    return points, dict(
        iterations=int(result.nit),
        converged=bool(result.success),
        objective=float(result.fun * scale),
    )


def _evaluate(spline, times, aircraft):
    return flatness(spline(times), spline(times, 1), spline(times, 2), aircraft)


def _force_ratio(reference, load, aircraft):
    thrust = reference[:, 8]
    return float(
        max(
            1.0,
            np.max(thrust) / aircraft.maximum_thrust_n,
            np.max(load) / aircraft.maximum_load,
            1.0 - np.min(thrust) / aircraft.maximum_thrust_n,
        )
    )


def _reallocate(points, knots, parameters, aircraft, settings, deadline):
    # Search the paper's uniform candidate stack around the initial knot interval.
    lower, upper, step = settings.time_scales
    candidates = np.unique(np.r_[np.arange(lower, upper + step / 2.0, step).round(10), 1.0])
    candidates = sorted(candidates, key=lambda scale: (abs(scale - 1.0), scale))
    spline = BSpline(knots, points, 3)
    dense = np.linspace(0.0, knots[-1], int(np.ceil(knots[-1] / settings.audit_period_s)) + 1)
    parameters = np.union1d(parameters, dense)
    position = spline(parameters)
    velocity, acceleration = spline(parameters, 1), spline(parameters, 2)
    limits = aircraft.limits
    best = (np.inf, np.inf)
    for scale in candidates:
        check_deadline(deadline, "time_reallocation")
        reference, load = flatness(position, velocity / scale, acceleration / scale**2, aircraft)
        speed = reference[:, 3]
        along = np.sum(velocity * acceleration, axis=1) / np.maximum(speed, 1e-8) / scale**3
        score = max(
            _force_ratio(reference, load, aircraft),
            np.max(speed) / limits.speed_max_m_s,
            limits.speed_min_m_s / max(np.min(speed), 1e-8),
            np.max(along) / limits.accel_max_m_s2,
            np.min(along) / limits.accel_min_m_s2,
        )
        if score < best[0]:
            best = (float(score), float(scale))
        if score <= 1.0:
            break
    return best


def _audit(spline, grid, aircraft, settings):
    duration = spline.t[-1]
    knot_times = np.unique(spline.t)
    time = np.union1d(
        knot_times, np.linspace(0.0, duration, int(np.ceil(duration / settings.audit_period_s)) + 1)
    )
    states, load = _evaluate(spline, time, aircraft)
    boxes = grid.boxes
    obstacles = dict(centers=boxes[:, :3], half_sizes=boxes[:, 3:], mask=np.ones(len(boxes), bool))
    # Cubic-spline acceleration is affine between knots. Bound the deviation
    # from every sampled chord by max(|p''|) * dt² / 8.
    max_acceleration = np.linalg.norm(spline(knot_times, 2), axis=1).max()
    chord_error = float(max_acceleration * np.diff(time).max() ** 2 / 8.0)
    clear = segments_clear(
        states[:, :3], obstacles, grid.bounds, settings.clearance_m + chord_error
    )
    limits = aircraft.limits
    velocity, acceleration = spline(time, 1), spline(time, 2)
    speed = states[:, 3]
    tangential_acceleration = (velocity * acceleration).sum(axis=1) / np.maximum(speed, 1e-8)
    curvature = (
        np.linalg.norm(np.cross(velocity, acceleration), axis=1) / np.maximum(speed, 1e-8) ** 3
    )
    dynamics = dict(
        speed=np.min(speed) >= limits.speed_min_m_s - 0.02
        and np.max(speed) <= limits.speed_max_m_s + 0.02,
        flight_path=np.min(states[:, 5]) >= limits.flight_path_min_rad - 0.001
        and np.max(states[:, 5]) <= limits.flight_path_max_rad + 0.001,
        bank=np.max(np.abs(states[:, 7])) <= limits.roll_max_rad + 0.001,
        turn_radius=np.max(curvature) <= 1.0 / limits.minimum_turn_radius_m + 0.0001,
        acceleration=np.min(tangential_acceleration) >= limits.accel_min_m_s2 - 0.02
        and np.max(tangential_acceleration) <= limits.accel_max_m_s2 + 0.02,
        thrust_and_load=_force_ratio(states, load, aircraft) <= 1.001,
    )
    failures = (["reference_clearance"] if not clear else []) + [
        name for name, passed in dynamics.items() if not passed
    ]
    return dict(
        clear=bool(clear),
        failures=failures,
        spline_chord_bound_m=chord_error,
        min_speed_m_s=float(speed.min()),
        max_speed_m_s=float(speed.max()),
        min_gamma_deg=float(np.rad2deg(states[:, 5].min())),
        max_gamma_deg=float(np.rad2deg(states[:, 5].max())),
        max_bank_deg=float(np.rad2deg(np.abs(states[:, 7]).max())),
        max_curvature_per_m=float(curvature.max()),
        min_tangential_accel_m_s2=float(tangential_acceleration.min()),
        max_tangential_accel_m_s2=float(tangential_acceleration.max()),
        min_thrust_n=float(states[:, 8].min()),
        max_thrust_n=float(states[:, 8].max()),
        max_load=float(load.max()),
        path_length_m=float(np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1).sum()),
    )


@dataclass(frozen=True)
class Trajectory:
    spline: BSpline
    route: np.ndarray
    initial_points: np.ndarray
    optimized_points: np.ndarray
    aircraft: Aircraft
    stage_wall_s: dict
    diagnostics: dict

    @property
    def duration(self):
        return float(self.spline.t[-1])

    def evaluate(self, time):
        return _evaluate(self.spline, np.atleast_1d(np.asarray(time, dtype=float)), self.aircraft)[
            0
        ]


def plan(
    grid, start, goal, heading, gamma, speed, aircraft, settings=Settings(), *, deadline=np.inf
):
    """Generate and audit one segment using Sections 3–5 of the paper."""
    stage_wall = {}
    started = perf_counter()
    limits = aircraft.limits
    search_bank = 0.75 * limits.roll_max_rad
    turn_radius = max(
        limits.minimum_turn_radius_m, speed**2 / (aircraft.gravity * np.tan(search_bank))
    )
    route = search_route(
        grid,
        start,
        goal,
        heading,
        gamma,
        (limits.flight_path_min_rad, limits.flight_path_max_rad),
        turn_radius,
        margin=settings.clearance_m,
        stride=settings.search_stride_m,
        heuristic_weight=settings.search_heuristic_weight,
        max_expansions=settings.max_expansions,
        deadline=deadline,
    )
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    spans = max(3, int(np.ceil(lengths[-1] / settings.control_spacing_m)))
    interval = lengths[-1] / (spans * speed)
    knots = _knots(spans + 3, interval)
    # Greville abscissae keep an initially straight, constant-speed route affine
    # across the short first and last derivative spans of a clamped spline.
    greville = (knots[1:-3] + knots[2:-2] + knots[3:-1]) / (3.0 * spans * interval)
    seed = np.column_stack(
        [np.interp(greville * lengths[-1], lengths, values) for values in route.T]
    )
    direction = np.array(
        [np.cos(gamma) * np.cos(heading), np.cos(gamma) * np.sin(heading), np.sin(gamma)]
    )
    seed[1] = seed[0] + speed * interval / 3.0 * direction
    stage_wall["initialization"] = perf_counter() - started

    started = perf_counter()
    derivatives = _derivative_matrices(knots, len(seed))
    sample = np.linspace(0.0, spans * interval, 2 * spans + 1)
    basis = BSpline(knots, np.eye(len(seed)), 3)
    dv, da = basis(sample, 1), basis(sample, 2)

    def spatial(points):
        cost, gradient = _spatial_cost(points, derivatives, grid, limits, settings)
        if settings.longitudinal_weight:
            longitudinal, long_gradient = _longitudinal_cost(
                points, dv, da, aircraft, settings.thrust_reserve_m_s2
            )
            weight = settings.bound_weight * settings.longitudinal_weight
            cost += weight * longitudinal
            gradient += weight * long_gradient
        return cost, gradient

    optimized, spatial_info = _optimize(seed, spatial, grid, deadline, "optimization", settings)
    stage_wall["optimization"] = perf_counter() - started

    started = perf_counter()
    ratio, time_scale = _reallocate(optimized, knots, sample, aircraft, settings, deadline)
    knots = knots * time_scale
    stage_wall["time_reallocation"] = perf_counter() - started

    started = perf_counter()
    tangent = np.diff(optimized, axis=0, append=optimized[-1:])
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)

    def curvature(points):
        return _curvature_cost(
            points, optimized, tangent, dv / time_scale, da / time_scale**2, aircraft, settings
        )

    refined, curvature_info = _optimize(optimized, curvature, grid, deadline, "curvature", settings)
    spline = BSpline(knots, refined, 3)
    stage_wall["curvature"] = perf_counter() - started
    diagnostics = _audit(spline, grid, aircraft, settings)
    diagnostics.update(
        time_scale=time_scale,
        reallocation_violation_ratio=ratio,
        optimization=spatial_info,
        curvature=curvature_info,
    )
    check_deadline(deadline, "audit")
    return Trajectory(spline, route, seed, optimized, aircraft, stage_wall, diagnostics)
