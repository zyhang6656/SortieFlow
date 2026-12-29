"""Incremental search with compiled scoring."""

from .. import incremental as inc
from ..incremental import clock, heapq, np, bounds, near, Record, Segment
from .kernel import Compiled
from unittest.mock import patch


class FastTree(inc.Tree):
    def __init__(self, *a, **kw):
        self.pending = []
        self.score = None
        self.insert_seconds = 0.0
        self.insert_count = 0
        super().__init__(*a, **kw)

    def set_scene(self, mobile):
        self.mobile = mobile
        self.boxes = np.vstack([self.fixed, mobile])
        self.bounds = bounds(mobile)
        if self.score is None:
            self.score = Compiled(self.boxes, self.goal, self.home)
        else:
            self.score.change(self.boxes)

    def price(self, n):
        return n.cost + 1.65 * float(self.score.nodes([n])[0])

    def add(self, n, direction, xyz, key=None):
        # Update dominance immediately. No heap reads occur inside a candidate batch.
        self.ticket += 1
        tic = clock()
        geom = Segment(xyz)
        self.time["edge_index"] += clock() - tic
        if key is None:
            key = self.key(n)
        self.nodes[n] = Record(key, 0.0, self.ticket, direction, geom)
        self.best[key] = n.cost
        self.pending.append(n)

    def flush(self):
        if not self.pending:
            return
        tic = clock()
        values = self.score.nodes(self.pending)
        self.insert_seconds += clock() - tic
        self.insert_count += len(self.pending)
        for n, v in zip(self.pending, values, strict=True):
            r = self.nodes[n]
            r.base = n.cost + 1.65 * float(v)
            heapq.heappush(self.opened, (r.base, r.ticket, n))
        self.pending.clear()

    # Same repair logic as Tree.update. Score the affected OPEN nodes in a single call.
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
        affected = [n for n, r in queue if n is not self.root and near(n, area)]
        changed = len(affected)
        if changed:
            for n, value in zip(affected, self.score.nodes(affected), strict=True):
                self.nodes[n].base = n.cost + 1.65 * float(value)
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


class FastSearch(inc.Search):
    def __init__(self, *args, **kwargs):
        with patch.object(inc, "Tree", FastTree):
            super().__init__(*args, **kwargs)

    def batch(self):
        ok = super().batch()
        self.tree.flush()
        return ok
