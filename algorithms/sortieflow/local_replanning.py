"""Replan with the state-supervised flow model."""

import heapq
from algorithms.common.constraints.batch_validation import first_entry
from algorithms.common.search.roundtrip import _key
from . import ranking
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.common.constraints.batch_validation import prefix_reasons, _intersections
from algorithms.common.constraints.task_gate import DIM
from algorithms.common.rollout.direct_100ms import Direct100msEngine
from algorithms.common.search.heuristic import tangent_legs
from .data import radius_condition
from .inference import CommandPredictor
from .model import FixedWingFM, features, VERSION
from .planner import WEIGHTS, guides, normalized
from .turn_check import radius_failures

DT = 0.1
MARGIN = 3.0
BATCH = 32


def visible(boxes, position, heading):
    """Intersect an axis-aligned box with the forward 150 m half-ball."""
    delta = boxes[:, :3] - position
    half = boxes[:, 3:]
    f = np.array([np.cos(heading), np.sin(heading), 0.0])
    closest = np.clip(0.0, delta - half, delta + half)
    inside = (closest @ f >= 0) & (np.linalg.norm(closest, axis=1) <= 150.0)
    # If the closest point is behind, check the box section on the FOV plane.
    side = np.array([-f[1], f[0]])
    lo = delta[:, :2] - half[:, :2]
    hi = delta[:, :2] + half[:, :2]
    parallel = np.abs(side) < 1e-12
    a, b = lo / np.where(parallel, 1, side), hi / np.where(parallel, 1, side)
    low = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
    high = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
    cut = (
        (~parallel | ((lo <= 0) & (hi >= 0))).all(1)
        & (low <= high)
        & (np.hypot(np.clip(0.0, low, high), closest[:, 2]) <= 150.0)
    )
    return inside | cut


def obstacles(boxes):
    return dict(centers=boxes[:, :3], half_sizes=boxes[:, 3:], mask=np.ones(len(boxes), bool))


def intersects(path, frames, margin=MARGIN):
    """Continuous swept test in box-relative coordinates, linear between frames."""
    if len(path) < 2 or not frames.shape[1]:
        return False
    delta = path[:, None, :] - frames[:, :, :3]
    half = frames[0, :, 3:] + margin
    a, d = delta[:-1], np.diff(delta, axis=0)
    parallel = np.abs(d) < 1e-12
    u, v = (-half - a) / np.where(parallel, 1, d), (half - a) / np.where(parallel, 1, d)
    enter = np.where(parallel, -np.inf, np.minimum(u, v)).max(2)
    leave = np.where(parallel, np.inf, np.maximum(u, v)).min(2)
    return bool(
        np.any(
            (np.maximum(enter, 0) <= np.minimum(leave, 1))
            & (~parallel | (np.abs(a) <= half)).all(2)
        )
    )


def clearance(path, frames):
    delta = np.abs(path[:, None, :] - frames[:, :, :3]) - frames[:, :, 3:]
    return (np.linalg.norm(np.maximum(delta, 0), axis=2) + np.minimum(delta.max(2), 0)).min(1)


class RollingFM:
    def __init__(self, native):
        assert DIM == 3
        ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        assert ck["version"] == VERSION and ck["epoch"] == 14
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = FixedWingFM().to(self.device).eval()
        model.load_state_dict(ck["model"])
        self.predictor = CommandPredictor(model)
        self.engine = Direct100msEngine(native, parallel=True)


class HybridRollingFM(RollingFM):
    """Predictor, flight engine and guide ranking table."""

    def __init__(self, native):
        super().__init__(native)
        with np.load(WEIGHTS.parent / "ranking.npz") as data:
            grid = np.indices(ranking.shape).reshape(6, -1).T
            self.table = ranking.score(grid, data["counts"], data["hits"]).reshape(ranking.shape)


def physical(u):
    c = u.copy()
    c[:, 0] *= np.deg2rad(50.0)
    c[:, 1] *= np.deg2rad(np.where(u[:, 1] >= 0, 25.0, 5.0))
    c[:, 2] = 15.0 + 5.0 * u[:, 2]
    return c


def risk(path, box, margin=3.0):
    return intersects(path, np.broadcast_to(box, (len(path), 1, 6)), margin=margin)


SAFETY = MARGIN
FIELDS = ("positions_enu", "qpos", "roll_rad", "flight_path_rad", "airspeed_m_s", "contact_count")


class RemainingLeg:
    def check(self, active, offset, seen, returning):
        stop = len(active["path"]) if returning else int(active["split"]) + 1
        remaining = active["path"][offset:stop]
        for idx, box in seen:
            if risk(remaining, box, SAFETY):
                self.trigger_id = idx
                return box
        return None


def snapshot(scene, tick, feature):
    mobile = scene.at(tick * DT)[scene.dynamic]
    return [
        (int(i), mobile[i].copy()) for i in np.flatnonzero(visible(mobile, feature[:3], feature[4]))
    ]


def conflict(path, seen):
    return next((i for i, b in seen if risk(path, b, SAFETY)), None)
