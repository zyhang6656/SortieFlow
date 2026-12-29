"""Swept obstacle and map-bound checks."""

import numpy as np

PLANNING_MARGIN_M = 3.0


def segments_clear(points, obstacles, bounds, margin):
    p = np.asarray(points)
    bounds = np.asarray(bounds)
    if not np.isfinite(p).all() or np.any(np.abs(p[:, :2]) > bounds[:2] / 2 - margin):
        return False
    if np.any((p[:, 2] <= margin) | (p[:, 2] >= bounds[2] - margin)):
        return False
    mask = np.asarray(obstacles["mask"], bool)
    if not np.any(mask):
        return True
    c = np.asarray(obstacles["centers"])[mask]
    h = np.asarray(obstacles["half_sizes"])[mask] + margin
    a = p[:-1, None, :]
    delta = np.diff(p, axis=0)[:, None, :]
    parallel = np.abs(delta) < 1e-12
    low, high = c - h, c + h
    t1 = np.divide(low - a, delta, out=np.zeros_like(a + low), where=~parallel)
    t2 = np.divide(high - a, delta, out=np.zeros_like(a + low), where=~parallel)
    inside = (a >= low) & (a <= high)
    enter = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(axis=-1)
    leave = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(axis=-1)
    return not bool(np.any(np.maximum(enter, 0.0) <= np.minimum(leave, 1.0)))
