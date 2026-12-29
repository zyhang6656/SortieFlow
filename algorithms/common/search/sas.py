"""Geometric reconstruction of CJA2025 Section 3.1 Modified SAS.

No aircraft integration or roll state is used here. Discretization, heading
labels and optional short terminal connection are disclosed reconstruction
choices; see docs/superpowers/specs/2026-11-09-modified-sas-design.md.
"""

from dataclasses import dataclass, asdict
import heapq
import math
import time
import numpy as np
from algorithms.common.search.geometry import segments_clear


@dataclass(frozen=True)
class SASSettings:
    speed_m_s: float = 15.0
    radius_bank_rad: float = math.radians(50.0)
    step_m: float | None = None
    turn_max_rad: float = math.radians(45.0)
    climb_max_rad: float = 0.0  # Local level-flight benchmark; paper uses 30 deg.
    turn_samples: int = 7
    climb_samples: int = 3
    heuristic_weight: float = 1.5
    inflation_factor: float = 1.0
    margin_m: float = 3.0
    position_grid_m: float = 3.0
    heading_grid_rad: float = math.radians(5.0)
    goal_radius_m: float = 2.0
    max_expansions: int = 20000
    max_length_m: float = 600.0
    allow_short_terminal: bool = True

    def __post_init__(self):
        vals = [v for v in asdict(self).values() if isinstance(v, (int, float))]
        if not np.isfinite(vals).all():
            raise ValueError("settings must be finite")
        if self.speed_m_s <= 0 or not 0 < self.radius_bank_rad < math.pi / 2:
            raise ValueError("invalid speed or radius bank")
        if self.step_m is None:
            object.__setattr__(self, "step_m", 2 * self.minimum_radius_m)
        if self.step_m < 2 * self.minimum_radius_m - 1e-10:
            raise ValueError("regular step must be at least twice minimum radius")
        if not 0 < self.turn_max_rad < math.pi or not 0 <= self.climb_max_rad < math.pi / 2:
            raise ValueError("invalid expansion angles")
        if any(
            not isinstance(n, int) or isinstance(n, bool) or n < 1
            for n in (self.turn_samples, self.climb_samples, self.max_expansions)
        ):
            raise ValueError("sample counts and budget must be positive integers")
        if (
            self.turn_samples < 3
            or self.turn_samples % 2 == 0
            or self.climb_samples < 3
            or self.climb_samples % 2 == 0
        ):
            raise ValueError("angular sample counts must be odd and at least three")
        if self.heuristic_weight < 1 or self.inflation_factor < 1 or self.margin_m < 0:
            raise ValueError("invalid weight or inflation")
        if (
            min(self.position_grid_m, self.heading_grid_rad, self.goal_radius_m, self.max_length_m)
            <= 0
        ):
            raise ValueError("grids, goal radius and length budget must be positive")

    @property
    def minimum_radius_m(self):
        return self.speed_m_s**2 / (9.80665 * math.tan(self.radius_bank_rad))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def goal_angles(position, heading, goal, settings):
    delta = np.asarray(goal) - position
    yaw = math.atan2(delta[1], delta[0])
    climb = math.atan2(delta[2], np.linalg.norm(delta[:2]))
    admissible = (
        abs(wrap(yaw - heading)) <= settings.turn_max_rad + 1e-12
        and abs(climb) <= settings.climb_max_rad + 1e-12
    )
    return yaw, climb, admissible


def successors(position, heading, goal, settings):
    """Full-length Eq.(1) steps; yaw offsets are relative to incoming heading."""
    s = settings
    angles = [
        (heading + t, c)
        for t in np.linspace(-s.turn_max_rad, s.turn_max_rad, s.turn_samples)
        for c in (
            np.linspace(-s.climb_max_rad, s.climb_max_rad, s.climb_samples)
            if s.climb_max_rad
            else [0.0]
        )
    ]
    yaw, climb, admissible = goal_angles(position, heading, goal, s)
    if admissible:
        angles.insert(0, (yaw, climb))
    result, seen = [], set()
    for yaw, climb in angles:
        key = (round(wrap(yaw), 12), round(climb, 12))
        if key in seen:
            continue
        seen.add(key)
        delta = s.step_m * np.array(
            [math.cos(yaw) * math.cos(climb), math.sin(yaw) * math.cos(climb), math.sin(climb)]
        )
        result.append((np.asarray(position) + delta, wrap(yaw)))
    return result


def search(start, goal, obstacles, bounds, *, initial_heading=0.0, settings=None):
    s = settings or SASSettings()
    started = time.perf_counter()
    start, goal, bounds = (
        np.asarray(start, float),
        np.asarray(goal, float),
        np.asarray(bounds, float),
    )
    if start.shape != (3,) or goal.shape != (3,) or bounds.shape != (3,):
        raise ValueError("expected 3D start, goal and bounds")
    if not np.isfinite(np.r_[start, goal, bounds, initial_heading]).all() or np.any(bounds <= 0):
        raise ValueError("invalid geometry")
    inflated = dict(obstacles, half_sizes=np.asarray(obstacles["half_sizes"]) * s.inflation_factor)

    def clear(a, b):
        return segments_clear(np.array([a, b]), inflated, bounds, s.margin_m)

    def key(p, yaw):
        return (*np.rint(p / s.position_grid_m).astype(int), round(wrap(yaw) / s.heading_grid_rad))

    expanded = 0

    def report(status, **extra):
        return dict(
            status=status,
            expanded=expanded,
            elapsed_s=time.perf_counter() - started,
            settings=asdict(s),
            minimum_radius_m=s.minimum_radius_m,
            **extra,
        )

    if not clear(start, start):
        return report("failed", reason="invalid_initial_clearance")
    if not clear(goal, goal):
        return report("failed", reason="invalid_goal_clearance")
    # Immutable parents: quantization never rewrites previously used states.
    nodes = [(start, wrap(initial_heading), -1, 0.0)]
    best = {key(start, initial_heading): 0.0}
    opened = [(s.heuristic_weight * np.linalg.norm(goal - start), 0)]
    while opened and expanded < s.max_expansions:
        _, index = heapq.heappop(opened)
        p, yaw, parent, cost = nodes[index]
        if cost > best.get(key(p, yaw), math.inf) + 1e-10:
            continue
        expanded += 1
        distance = float(np.linalg.norm(goal - p))
        _, _, admissible = goal_angles(p, yaw, goal, s)
        terminal = (
            s.allow_short_terminal
            and 1e-10 < distance <= s.step_m
            and admissible
            and cost + distance <= s.max_length_m
            and clear(p, goal)
        )
        if distance <= s.goal_radius_m or terminal:
            path = [goal] if terminal else []
            cursor = index
            while cursor >= 0:
                path.append(nodes[cursor][0])
                cursor = nodes[cursor][2]
            path = np.array(path[::-1])
            return report(
                "complete",
                path=path,
                short_terminal_used=bool(terminal and distance < s.step_m - 1e-9),
                length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            )
        if cost + s.step_m > s.max_length_m:
            continue
        for endpoint, new_yaw in successors(p, yaw, goal, s):
            if not clear(p, endpoint):
                continue
            k, newcost = key(endpoint, new_yaw), cost + s.step_m
            if newcost >= best.get(k, math.inf) - 1e-10:
                continue
            best[k] = newcost
            nodes.append((endpoint, new_yaw, index, newcost))
            priority = newcost + s.heuristic_weight * np.linalg.norm(goal - endpoint)
            heapq.heappush(opened, (priority, len(nodes) - 1))
    return report("failed", reason="expansion_limit" if opened else "open_set_exhausted")
