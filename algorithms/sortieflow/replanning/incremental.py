"""Isolated, reactive updates to one fixed-switch-state Hybrid A* search."""

from collections import Counter
from dataclasses import dataclass, field
import heapq
import math
from time import perf_counter as clock

import numpy as np
from ..local_replanning import physical, SAFETY
import torch
from algorithms.common.search.roundtrip import _key
from algorithms.sortieflow.local_replanning import intersects, obstacles
from algorithms.sortieflow import planner as gl
from dynamics.reference import GRAVITY
from ..obstacle import ObstacleEstimate, T


@dataclass
class Record:
    key: tuple
    base: float
    ticket: int
    direction: int = -1
    edge: object = None
    remaining: list = field(default_factory=lambda: list(range(16)))
    visits: int = 0
    ranked: int = -1
    queued: bool = True


class Segment:
    """Dense 4 ms trajectory with a conservative broad-phase envelope."""

    def __init__(self, points):
        self.xyz = points.copy()
        self.low = self.xyz.min(0)
        self.high = self.xyz.max(0)

    def hit(self, boxes, bounds):
        for lo, hi, box in bounds:
            if (
                self.high[0] < lo[0]
                or self.low[0] > hi[0]
                or self.high[1] < lo[1]
                or self.low[1] > hi[1]
                or self.high[2] < lo[2]
                or self.low[2] > hi[2]
            ):
                continue
            if intersects(self.xyz, np.broadcast_to(box, (len(self.xyz), 1, 6)), margin=SAFETY):
                return True
        return False


def bounds(mobile):
    return [(b[:3] - b[3:] - SAFETY, b[:3] + b[3:] + SAFETY, b) for b in mobile]


def near(n, area):
    x, y, z, v = n.feature[:4]
    r = T * v
    return any(
        lo[0] - r <= x <= hi[0] + r and lo[1] - r <= y <= hi[1] + r and lo[2] - r <= z <= hi[2] + r
        for lo, hi, _ in area
    )


class Tree:
    def __init__(self, root, fixed, mobile, goal, home, table=None):
        self.root, self.fixed, self.goal, self.home, self.table = root, fixed, goal, home, table
        self.time = Counter()
        self.count = Counter()
        self.ticket = 0
        self.version = 0
        self.log = []
        self.nodes = {root: Record(self.key(root), 0.0, 0)}
        self.best = {self.key(root): 0.0}
        self.opened = [(0.0, 0, root)]
        self.watched = {}
        self.solution = None
        self.set_scene(mobile)

    def set_scene(self, mobile):
        self.mobile = mobile
        self.boxes = np.vstack([self.fixed, mobile])
        self.bounds = bounds(mobile)
        self.score = ObstacleEstimate(self.boxes, gl.three_range_guides, -GRAVITY[2])

    @staticmethod
    def key(n):
        return n.returning, _key(n.feature)

    def price(self, n):
        return n.cost + 1.65 * self.score(n.feature, n.returning, self.goal, self.home, 24.0)

    def add(self, n, direction, xyz, key=None):
        base = self.price(n)
        self.ticket += 1
        start = clock()
        geom = Segment(xyz)
        self.time["edge_index"] += clock() - start
        if key is None:
            key = self.key(n)
        self.nodes[n] = Record(key, base, self.ticket, direction, geom)
        self.best[key] = n.cost
        heapq.heappush(self.opened, (base, self.ticket, n))

    def watch(self, n, direction, xyz):
        geom = Segment(xyz)
        if geom.hit(self.mobile, self.bounds):
            self.watched[n, direction] = geom
            self.count["blocked"] += 1

    def hold(self, n, direction, xyz):
        self.solution = (n, direction, Segment(xyz))

    def ordered_indices(self, n):
        aim = self.home if n.returning else self.goal
        pts = gl.three_range_guides(n.feature, aim)
        if self.table is None or not len(self.boxes):
            return pts, list(range(len(pts)))
        ix = gl.ranking.indices(n.feature, pts, self.boxes)
        score = self.table[tuple(ix.T)]
        distance = np.linalg.norm(pts - aim, axis=1)
        clearance = (
            (np.abs(pts[:, None] - self.boxes[None, :, :3]) - self.boxes[None, :, 3:]).max(2).min(1)
        )
        weight = score - 0.013 * (distance - distance.min()) - 1.5 * (clearance <= 3.0)
        return pts, np.argsort(-weight, kind="stable").tolist()

    def take(self):
        work, choices, deferred = [], [], []
        selected = 0
        while self.opened and len(work) < 32 and selected < 8:
            f, _, n = heapq.heappop(self.opened)
            r = self.nodes[n]
            r.queued = False
            if n.cost > self.best[r.key] + 1.0e-8:
                continue
            selected += 1
            if r.visits == 0:
                self.count["expanded"] += 1
                self.count["back" if n.returning else "out"] += 1
            if r.ranked != self.version:
                tic = clock()
                pts, order = self.ordered_indices(n)
                r.remaining = [k for k in order if k in r.remaining]
                r.ranked = self.version
                if r.visits:
                    self.time["rerank"] += clock() - tic
                r.points = pts
            limit = min(len(r.remaining), 4, 32 - len(work))
            for k in r.remaining[:limit]:
                work.append((n, r.points[k]))
                choices.append(k)
            r.remaining = r.remaining[limit:]
            r.visits += 1
            if r.remaining:
                deferred.append((n, r, f))
        for n, r, f in deferred:
            self.ticket += 1
            r.ticket = self.ticket
            r.queued = True
            heapq.heappush(self.opened, (f + 32, self.ticket, n))
        return work, choices

    def update(self, mobile):
        if np.array_equal(mobile, self.mobile):
            return
        start = clock()
        area = self.bounds + bounds(mobile)
        self.set_scene(mobile)
        self.version += 1
        self.count["updates"] += 1
        self.time["scene"] += clock() - start
        a = clock()
        dead = set()
        restore = []
        # Insertion order is topological. Descendants of a cut edge cannot survive.
        for n, r in self.nodes.items():
            if n is self.root:
                continue
            if n.parent in dead:
                dead.add(n)
            elif r.edge.hit(mobile, self.bounds):
                dead.add(n)
                restore.append((n.parent, r.direction))
        lost = False
        if self.solution:
            end, direction, edge = self.solution
            if end.parent in dead or edge.hit(mobile, self.bounds):
                if end.parent not in dead:
                    restore.append((end.parent, direction))
                self.solution = None
                lost = True
                self.count["withdrawn"] += 1
        for pair, edge in list(self.watched.items()):
            if pair[0] in dead:
                del self.watched[pair]
            elif not edge.hit(mobile, self.bounds):
                restore.append(pair)
                del self.watched[pair]
        b = clock()
        self.time["recheck"] += b - a
        if dead:
            for n in dead:
                del self.nodes[n]
            self.best.clear()
            for n, r in self.nodes.items():
                self.best[r.key] = n.cost
        for n, k in restore:
            r = self.nodes[n]
            if k not in r.remaining:
                r.remaining.append(k)
            r.ranked = -1
        self.count["pruned"] += len(dead)
        self.count["restored"] += len(restore)
        queue = []
        for n, r in self.nodes.items():
            if not r.remaining:
                continue
            if not r.queued:
                if n.cost > self.best[r.key] + 1.0e-8:
                    continue
                self.ticket += 1
                r.ticket = self.ticket
                r.queued = True
            queue.append((n, r))
        c = clock()
        self.time["repair"] += c - b
        changed = 0
        for n, r in queue:
            if n is not self.root and near(n, area):
                r.base = self.price(n)
                changed += 1
        self.count["rescored"] += changed
        d = clock()
        self.time["rescore"] += d - c
        self.opened = [(r.base + 32 * r.visits, r.ticket, n) for n, r in queue]
        heapq.heapify(self.opened)
        end = clock()
        self.time["heap"] += end - d
        self.log.append(
            dict(
                nodes=len(self.nodes),
                open=len(queue),
                pruned=len(dead),
                restored=len(restore),
                rescored=changed,
                lost=lost,
                ms=(end - start) * 1000,
            )
        )


from algorithms.sortieflow.planner import (
    features,
    FM_ODE_STEPS,
    normalized,
    first_safe,
    filter_extensions,
    radius_failures,
    radius_condition,
    route_to,
    _join,
    validate_native_trace,
)


def dense(tr, i, j):
    a = tr["positions_enu"][i, : j + 1]
    return np.concatenate([a[:1, 0], a[:, 1:].reshape(-1, 3)])


class Search:
    def __init__(self, solver, x, returning, previous, prior, fixed, mobile):
        self.p = solver.p
        root = gl.Node(x, self.p.engine.features(x), None, [], returning, 0.0)
        self.tree = Tree(root, fixed, mobile, solver.goal, solver.home, self.p.table)
        self.previous, self.prior = previous, prior
        self.times = Counter()
        self.outcomes = Counter()
        self.candidate = None
        self.nearest = [float(np.linalg.norm(solver.goal - solver.home)), None]

    def expand(self, work):
        world, root, prior, previous_speed, times = (
            self.tree,
            self.tree.root,
            self.prior,
            self.previous,
            self.times,
        )
        goal, home, engine, predictor, device = (
            world.goal,
            world.home,
            self.p.engine,
            self.p.predictor,
            self.p.device,
        )
        engine.obstacles = obstacles(world.boxes)
        tic = clock()
        size = len(work)
        work = work + [work[-1]] * (32 - size)
        parents = [n for n, _ in work]
        pts = np.stack([p for _, p in work])
        aims = np.stack([home if n.returning else goal for n in parents])
        x = np.stack([n.feature for n in parents])
        v = np.array(
            [
                n.edges[-1]["controls"][-1, 2] * 5 + 15 if n.edges else previous_speed
                for n in parents
            ]
        )
        cond = np.stack([radius_condition(n.feature, p, n.returning, world.boxes) for n, p in work])
        f = features(
            *(torch.as_tensor(a, device=device, dtype=torch.float32) for a in (x, pts, v, cond))
        )
        start_tensor = torch.as_tensor(x, device=device, dtype=torch.float32)
        speed_tensor = torch.as_tensor(v, device=device, dtype=torch.float32)
        state = np.stack([n.state for n in parents])
        cmd = predictor.commands(engine, state, f, start_tensor, speed_tensor, steps=FM_ODE_STEPS)
        u = normalized(cmd)
        mid = clock()
        states, tr = engine.simulate_batch(state, cmd)
        end = clock()
        last, reasons = first_safe(tr, u, pts, aims, v, engine)
        filter_extensions(tr, parents, last, reasons, size)
        if prior is not None:
            for i, n in enumerate(parents[:size]):
                if n is root and not reasons[i]:
                    triple = np.stack([prior, root.feature[:3], tr["positions_enu"][i, 0, -1]])
                    if radius_failures(triple[None], [3])[0]:
                        reasons[i] = "turn_radius"
        times["inference_and_input_s"] += mid - tic - predictor.rollout_s
        times["dynamics_s"] += end - mid + predictor.rollout_s
        times["safety_s"] += clock() - end
        return states, tr, last, reasons, u, pts, parents

    def update(self, mobile):
        self.tree.update(mobile)
        if self.tree.solution is None:
            self.candidate = None

    def batch(self):
        tree = self.tree
        assert self.candidate is None
        work, choices = tree.take()
        if not work:
            return False
        states, tr, last, reasons, u, points, nodes = self.expand(work)
        size = len(work)
        self.outcomes.update(reasons[:size].tolist())
        tree.count["batches"] += 1
        # Track only rejected attempts overlapping a currently sensed moving box.
        tic = clock()
        if len(tree.mobile):
            for i in np.flatnonzero(reasons[:size] == "constraints"):
                tree.watch(nodes[i], choices[i], dense(tr, i, last[i]))
        tree.time["blocked_index"] += clock() - tic
        for i in range(size):
            tree.count["attempts"] += 1
            if reasons[i]:
                continue
            n, j = nodes[i], last[i]
            ends = tr["positions_enu"][i, : j + 1, -1]
            aim = tree.home if n.returning else tree.goal
            distance = float(np.linalg.norm(ends[-1] - aim))
            reached = distance <= 2.0
            assert reached or np.linalg.norm(ends[-1] - points[i]) <= 2.0
            s = states[i, j]
            x = self.p.engine.features(s)
            key = (n.returning or reached, _key(x))
            ds = np.linalg.norm(np.diff(np.vstack([n.feature[:3], ends]), axis=0), axis=1)
            cost = n.cost + float(ds.sum())
            if cost > 3000 or (not reached and cost >= tree.best.get(key, math.inf) - 1e-9):
                continue
            edge = dict(
                controls=u[i, : j + 1],
                trace={k: np.concatenate([a[i, :1, 0], a[i, : j + 1, -1]]) for k, a in tr.items()},
                guides=points[i],
                ticks=int(j + 1),
            )
            child = gl.Node(s, x, n, [edge], key[0], cost)
            index = int(n.returning)
            if self.nearest[index] is None or self.nearest[index] > distance:
                self.nearest[index] = distance
            tic = clock()
            xyz = dense(tr, i, j)
            tree.time["dense_edge"] += clock() - tic
            if n.returning and reached:
                edges = route_to(child)
                trace = _join(edges)
                controls = np.vstack([e["controls"] for e in edges])
                positions = trace["positions_enu"]
                if radius_failures(positions[None], [len(positions)])[0]:
                    continue
                check = validate_native_trace(
                    trace,
                    controls,
                    dt_s=0.1,
                    previous_speed=self.previous,
                    obstacles=self.p.engine.obstacles,
                    bounds=self.p.engine.bounds,
                )
                if not check.valid:
                    continue
                split = (
                    0
                    if tree.root.returning
                    else int(np.flatnonzero(np.linalg.norm(positions - tree.goal, axis=1) <= 2)[0])
                )
                self.candidate = dict(
                    path=positions,
                    cmd=physical(controls),
                    split=split,
                    guides=np.stack([e["guides"] for e in edges]),
                    ticks=np.array([e["ticks"] for e in edges]),
                    expanded=tree.count["expanded"],
                )
                tree.hold(child, choices[i], xyz)
                break
            tree.add(child, choices[i], xyz, key)
        return True
