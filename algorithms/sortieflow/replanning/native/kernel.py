"""Batched C++ scoring with one scratch array per search tree."""

import ctypes as ct
import numpy as np
from .build import library, build

if not library().exists():
    build()
from ... import obstacle as g
from dynamics.reference import GRAVITY
from algorithms.sortieflow.planner import three_range_guides

_binary = ct.CDLL(str(library()))
_scores = _binary.scores
P = ct.c_void_p
I = ct.c_size_t
_scores.argtypes = [P, P, I, I, P, P, I, P, P, P, P]
_scores.restype = None


class Compiled:
    def __init__(self, boxes, goal, home):
        self.config = np.array(
            [
                *goal,
                *home,
                24.0,
                float(-GRAVITY[2]) * g.tan(g.LIMITS.roll_max_rad),
                1.0 / g.LIMITS.minimum_turn_radius_m,
                *g.SLOPES,
                g.T,
                g.EPS,
            ],
            np.float64,
        )
        assert self.config.shape == (13,)
        self.checked = 0
        self.change(boxes)

    def change(self, boxes):
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
        self.raw = b
        self.reference = None
        half = b[:, 3:] + g.PLANNING_MARGIN_M
        self.boxes = np.empty_like(b, order="C")
        self.boxes[:, ::2] = b[:, :3] - half
        self.boxes[:, 1::2] = b[:, :3] + half
        self.local = np.empty_like(self.boxes)
        self.args = (
            self.config.ctypes.data,
            self.boxes.ctypes.data,
            len(b),
            self.local.ctypes.data,
        )

    def compute(self, states, phases, points=None):
        x = np.ascontiguousarray(states, dtype=np.float64)
        r = np.ascontiguousarray(phases, dtype=np.uint8)
        if x.ndim != 2 or x.shape[1] < 6 or r.shape != (len(x),):
            raise ValueError("Expected rows of flight states and one phase per state")
        out = np.empty(len(x), dtype=np.float64)
        if points is not None:
            if (
                points.shape != (len(x), 16, 3)
                or points.dtype != np.float64
                or not points.flags.c_contiguous
                or not points.flags.writeable
            ):
                raise ValueError("Expected writable (n,16,3) float64 array")
        flags = np.empty(len(x), dtype=np.uint8)
        _scores(
            x.ctypes.data,
            r.ctypes.data,
            len(x),
            x.shape[1],
            *self.args,
            out.ctypes.data,
            None if points is None else points.ctypes.data,
            flags.ctypes.data,
        )
        for i in np.flatnonzero(flags):
            if self.reference is None:
                self.reference = g.ObstacleEstimate(self.raw, three_range_guides, -GRAVITY[2])
            goal, home = self.config[:3], self.config[3:6]
            out[i] = self.reference(x[i], bool(r[i]), goal, home, 24.0)
            if points is not None:
                points[i] = three_range_guides(x[i], home if r[i] else goal)
            self.checked += 1
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite heuristic")
        return out

    def inspect(self, states, phases):
        points = np.empty((len(states), 16, 3))
        return self.compute(states, phases, points), points

    def nodes(self, nodes):
        return self.compute([n.feature for n in nodes], [n.returning for n in nodes])
