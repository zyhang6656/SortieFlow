"""SAS*+JITEP outbound and return search."""

import heapq
import math
import time
import numpy as np

from algorithms.common.constraints.task_gate import DIM
from algorithms.common.search.roundtrip import Node, route_to, _join, _key
from algorithms.common.search.sas import SASSettings


def horizontal(a, b):
    return float(np.linalg.norm(a[:DIM] - b[:DIM]))


def length(edges):
    return sum(
        float(np.linalg.norm(np.diff(e["trace"]["positions_enu"], axis=0), axis=1).sum())
        for e in edges
    )


def joint_search(
    engine,
    initial,
    target,
    seconds=300.0,
    *,
    max_length_m,
    shooter_factory,
    waypoint_candidates,
    finish_route,
    progress=None,
):
    from algorithms.common.search.heuristic import roundtrip_estimate

    radius = SASSettings().minimum_radius_m
    started = time.perf_counter()
    deadline = started + seconds
    last_progress = started
    home = engine.features(initial)
    root = Node(initial, home, None, [], False, 0.0)
    opened = [(0.0, 0, root)]
    best = {(False, _key(home)): 0.0}
    expanded = [0, 0]
    attempts = accepted = ticket = switches = rejected_home = 0
    edge_failures = {}
    nearest = [math.inf, math.inf]
    farthest = root

    def report(**kw):
        kw["edge_failures"] = edge_failures.copy()
        return dict(
            expanded=expanded,
            attempts=attempts,
            accepted=accepted,
            switches=switches,
            rejected_home=rejected_home,
            wall_s=time.perf_counter() - started,
            **kw,
        )

    while opened and time.perf_counter() < deadline:
        _, _, node = heapq.heappop(opened)
        phase = node.returning
        if node.cost > best[(phase, _key(node.feature))] + 1e-9:
            continue
        expanded[int(phase)] += 1
        if phase and horizontal(node.feature, home) <= 2.0:
            edges = route_to(node)
            split = next(
                i
                for i, e in enumerate(edges, 1)
                if horizontal(e["trace"]["positions_enu"][-1], target) <= 2.0
            )
            result = finish_route(engine, initial, node.state, edges, split)
            if time.perf_counter() >= deadline:
                break
            if result is not None:
                return report(**result)
            rejected_home += 1
        aim = home[:3] if phase else target
        candidates = waypoint_candidates(node.feature, aim)
        if not len(candidates):
            continue
        shooter = shooter_factory(engine, node, aim, deadline)
        shooter.prepare(candidates)
        for candidate in candidates:
            now = time.perf_counter()
            if progress is not None and now - last_progress >= 30.0:
                progress(
                    report(
                        status="searching",
                        nearest_home_m=None if math.isinf(nearest[1]) else nearest[1],
                    )
                )
                last_progress = now
            if now >= deadline:
                break
            attempts += 1
            r = shooter.connect(candidate)
            if not r["valid"]:
                reason = r.get("reason", "rejected")
                edge_failures[reason] = edge_failures.get(reason, 0) + 1
                continue
            accepted += 1
            z = engine.features(r["state"])
            dist = horizontal(z, aim)
            next_phase = phase or dist <= 2.0
            g = node.cost + length(r["edges"])
            key = (next_phase, _key(z))
            if g > max_length_m or g >= best.get(key, math.inf) - 1e-9:
                continue
            child = Node(r["state"], z, node, r["edges"], next_phase, g)
            if next_phase and not phase:
                switches += 1
            if dist < nearest[int(phase)]:
                nearest[int(phase)] = dist
                if phase or not farthest.returning:
                    farthest = child
            h = roundtrip_estimate(z, next_phase, target, home, radius)
            best[key] = g
            ticket += 1
            heapq.heappush(opened, (g + 1.5 * h, ticket, child))
    edges = route_to(farthest)
    split = next(
        (
            i
            for i, e in enumerate(edges, 1)
            if horizontal(e["trace"]["positions_enu"][-1], target) <= 2.0
        ),
        None,
    )
    return report(
        status="failed",
        reason="wall_time_limit" if time.perf_counter() >= deadline else "open_set_exhausted",
        split=split,
        nearest_home_m=None if math.isinf(nearest[1]) else nearest[1],
        trajectory=_join(edges) if edges else {},
        partial_m=length(edges),
    )
