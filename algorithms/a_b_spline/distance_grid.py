"""Occupancy ESDF and turn-limited A* for Du et al. (2026), Sections 3 and 4.3."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, product
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt

from algorithms.common.search.geometry import segments_clear


class PlanningFailure(ValueError):
    def __init__(self, stage, reason, **details):
        super().__init__(reason)
        self.stage = stage
        self.details = details


def check_deadline(deadline, stage):
    if perf_counter() >= deadline:
        raise PlanningFailure(stage, "planning_budget_exhausted")


_CORNERS = np.array(list(product((0, 1), repeat=3)))


@dataclass(frozen=True)
class DistanceGrid:
    values: np.ndarray
    origin: np.ndarray
    resolution: np.ndarray
    bounds: np.ndarray
    boxes: np.ndarray

    @classmethod
    def build(cls, boxes, bounds, resolution=(2.0, 2.0, 1.0)):
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 6)
        bounds, resolution = (
            np.asarray(bounds, dtype=float),
            np.broadcast_to(resolution, (3,)).astype(float),
        )
        origin = np.r_[-bounds[:2] / 2.0, 0.0]
        shape = np.ceil(bounds / resolution).astype(int) + 1
        occupied = np.zeros(tuple(shape), dtype=bool)
        for axis in range(3):
            edge = [slice(None)] * 3
            for index in (0, -1):
                edge[axis] = index
                occupied[tuple(edge)] = True
        for center, half in zip(boxes[:, :3], boxes[:, 3:]):
            low = np.maximum(0, np.ceil((center - half - origin) / resolution - 0.5).astype(int))
            high = np.minimum(
                shape - 1, np.floor((center + half - origin) / resolution + 0.5).astype(int)
            )
            if np.all(high >= low):
                occupied[tuple(slice(a, b + 1) for a, b in zip(low, high))] = True
        if occupied.all():
            raise PlanningFailure("initialization", "grid_has_no_free_space")
        outside = distance_transform_edt(~occupied, sampling=resolution).astype(np.float32)
        inside = distance_transform_edt(occupied, sampling=resolution)
        outside[occupied] = -inside[occupied]
        return cls(outside, origin, resolution, bounds, boxes)

    def sample(self, points):
        """Trilinear interpolation and its derivative in ENU coordinates."""
        u = np.clip(
            (np.asarray(points) - self.origin) / self.resolution,
            0.0,
            np.array(self.values.shape) - 1.0,
        )
        base = np.minimum(u.astype(int), np.array(self.values.shape) - 2)
        fractions = u - base
        indices = base[:, None, :] + _CORNERS
        corners = self.values[tuple(np.moveaxis(indices, -1, 0))]
        weights = np.where(_CORNERS, fractions[:, None], 1.0 - fractions[:, None])
        distances = np.sum(corners * weights.prod(axis=-1), axis=1)
        derivatives = []
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            slope = (2 * _CORNERS[:, axis] - 1) / self.resolution[axis]
            derivatives.append(np.sum(corners * slope * weights[..., other].prod(axis=-1), axis=1))
        return distances, np.column_stack(derivatives)

    def free(self, points, margin):
        points = np.asarray(points)
        indices = np.rint((points - self.origin) / self.resolution).astype(int)
        indices = np.clip(indices, 0, np.array(self.values.shape) - 1)
        low, high = self.origin + margin, self.origin + self.bounds - margin
        return np.all((points > low) & (points < high), axis=-1) & (
            self.values[tuple(np.moveaxis(indices, -1, 0))] >= margin
        )


def _clear_edges(point, offsets, low, high):
    """Check all outgoing lattice edges against clearance-inflated AABBs."""
    reachable_low = point + np.minimum(0.0, offsets.min(axis=0))
    reachable_high = point + np.maximum(0.0, offsets.max(axis=0))
    nearby = np.all((low <= reachable_high) & (high >= reachable_low), axis=1)
    if not np.any(nearby):
        return np.ones(len(offsets), dtype=bool)
    low, high = low[nearby] - point, high[nearby] - point
    delta = offsets[:, None, :]
    parallel = abs(delta) < 1e-12
    shape = (len(offsets), len(low), 3)
    t1 = np.divide(low, delta, out=np.zeros(shape), where=~parallel)
    t2 = np.divide(high, delta, out=np.zeros(shape), where=~parallel)
    inside = (low <= 0.0) & (high >= 0.0)
    enter = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(axis=-1)
    leave = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(axis=-1)
    return ~np.any(np.maximum(enter, 0.0) <= np.minimum(leave, 1.0), axis=1)


def search_route(
    grid,
    start,
    goal,
    heading,
    gamma,
    gamma_limits,
    turn_radius,
    *,
    margin,
    stride,
    heuristic_weight=1.0,
    max_expansions=30000,
    deadline=np.inf,
):
    """Search lattice positions with incoming directions as part of the A* state."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    failure_stage = "initialization"
    if not grid.free(np.array([start, goal]), margin).all():
        raise PlanningFailure(failure_stage, "endpoint_outside_free_grid")
    if np.linalg.norm(goal - start) < 1e-6:
        raise PlanningFailure(failure_stage, "coincident_endpoints")

    headings = np.arange(24) * (2.0 * np.pi / 24.0)
    ring = np.column_stack((np.cos(headings), np.sin(headings))) / grid.resolution[:2]
    xy = np.unique(np.rint(stride * ring).astype(int), axis=0)
    xy_short = np.unique(np.rint(0.5 * stride * ring).astype(int), axis=0)
    dz = int(stride / grid.resolution[2])
    offsets = np.array(
        [(x, y, z) for x, y in np.vstack((xy, xy_short)) for z in range(-dz, dz + 1)]
    )
    directions = offsets * grid.resolution
    horizontal = np.linalg.norm(directions[:, :2], axis=1)
    climbs = np.arctan2(directions[:, 2], horizontal)
    usable = (climbs >= gamma_limits[0] - 1e-10) & (climbs <= gamma_limits[1] + 1e-10)
    offsets, directions, climbs, horizontal = (
        offsets[usable],
        directions[usable],
        climbs[usable],
        horizontal[usable],
    )
    short = horizontal < 0.75 * stride
    pitches = np.r_[climbs, gamma]
    azimuths = np.r_[np.arctan2(directions[:, 1], directions[:, 0]), heading]
    lengths = np.linalg.norm(directions, axis=1)
    turn = azimuths[None, :-1] - azimuths[:, None]
    turn = np.abs(np.arctan2(np.sin(turn), np.cos(turn)))
    pitch_change = np.abs(climbs[None] - pitches[:, None])
    previous_lengths = np.r_[np.minimum(horizontal, stride), 0.0]
    turn_limits = (
        0.5 * (previous_lengths[:, None] + np.minimum(horizontal[None, :], stride)) / turn_radius
    )
    allowed = (turn <= turn_limits + 1e-10) & (pitch_change <= 0.30)
    # At departure the aircraft has a measured tangent, whereas interior
    # directions describe the chord between two consecutive samples.
    neighbors = [np.flatnonzero(row) for row in allowed]

    spacing = min(grid.resolution)
    fractions = np.linspace(0.0, 1.0, int(np.ceil(lengths.max() / spacing)) + 1)[1:]
    edge_samples = directions[:, None, :] * fractions[None, :, None]
    initial = (0, 0, 0, len(offsets))
    queue_id = count()
    queue = [(heuristic_weight * np.linalg.norm(goal - start), next(queue_id), 0.0, initial)]
    costs, parents = {initial: 0.0}, {initial: None}
    obstacles = dict(
        centers=grid.boxes[:, :3], half_sizes=grid.boxes[:, 3:], mask=np.ones(len(grid.boxes), bool)
    )
    low = obstacles["centers"] - obstacles["half_sizes"] - margin
    high = obstacles["centers"] + obstacles["half_sizes"] + margin
    if np.any(
        np.all(
            (np.array([start, goal])[:, None, :] >= low)
            & (np.array([start, goal])[:, None, :] <= high),
            axis=-1,
        )
    ):
        raise PlanningFailure(failure_stage, "endpoint_inside_inflated_obstacle")
    expanded, nearest_goal = 0, np.linalg.norm(goal - start)
    while queue and expanded < max_expansions:
        check_deadline(deadline, failure_stage)
        _, _, cost, key = heappop(queue)
        if cost != costs[key]:
            continue
        expanded += 1
        cell, incoming = np.asarray(key[:3]), key[3]
        point = start + cell * grid.resolution
        delta = goal - point
        remaining = np.linalg.norm(delta)
        nearest_goal = min(nearest_goal, remaining)
        azimuth = np.arctan2(delta[1], delta[0]) - azimuths[incoming]
        pitch = np.arctan2(delta[2], np.linalg.norm(delta[:2]))
        chord_turn = np.abs(np.arctan2(np.sin(azimuth), np.cos(azimuth)))
        turn_limit = 0.5 * (previous_lengths[incoming] + min(remaining, stride)) / turn_radius
        can_attach = remaining < 1e-6 or (
            chord_turn <= turn_limit + 1e-10
            and abs(pitch - pitches[incoming]) <= 0.30
            and gamma_limits[0] - 1e-10 <= pitch <= gamma_limits[1] + 1e-10
        )
        if can_attach:
            if segments_clear(np.array([point, goal]), obstacles, grid.bounds, margin):
                path = [goal] if remaining >= 1e-6 else []
                while key is not None:
                    path.append(start + np.asarray(key[:3]) * grid.resolution)
                    key = parents[key]
                return np.array(path[::-1])
        candidates = neighbors[incoming]
        if remaining > 3.0 * stride:
            candidates = candidates[~short[candidates]]
        candidates = candidates[grid.free(point + edge_samples[candidates], margin).all(axis=1)]
        if len(candidates):
            candidates = candidates[_clear_edges(point, directions[candidates], low, high)]
        for direction_index in candidates:
            new_cell = cell + offsets[direction_index]
            new_key = (*new_cell, int(direction_index))
            new_cost = cost + lengths[direction_index]
            if new_cost < costs.get(new_key, np.inf):
                costs[new_key], parents[new_key] = new_cost, key
                estimate = np.linalg.norm(delta - directions[direction_index])
                heappush(
                    queue,
                    (new_cost + heuristic_weight * estimate, next(queue_id), new_cost, new_key),
                )
    reason = "astar_expansion_limit" if expanded == max_expansions else "astar_open_set_exhausted"
    raise PlanningFailure(
        failure_stage, reason, expansions=expanded, nearest_goal_m=float(nearest_goal)
    )
