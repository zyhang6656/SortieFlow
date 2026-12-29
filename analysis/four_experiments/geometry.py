"""Reproduce the geometry tables and figures from saved trajectories, from any cwd."""

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def read(path):
    return json.loads(path.read_bytes())


@dataclass
class Trace:
    p: np.ndarray
    t: np.ndarray
    v: np.ndarray
    gamma: np.ndarray
    bank: np.ndarray
    kind: str

    def ticks(self):
        times = np.arange(int(np.floor(self.t[-1] * 10 + 1e-7)) + 1) * 0.1
        return np.column_stack([np.interp(times, self.t, axis) for axis in self.p.T])

    def subset(self, part):
        return Trace(
            self.p[part],
            self.t[part] - self.t[part][0],
            self.v[part],
            self.gamma[part],
            self.bank[part],
            self.kind,
        )


def raw(data, prefix, step):
    p = data[prefix + "positions_enu"].astype(float)
    return Trace(
        p,
        np.arange(len(p)) * step,
        data[prefix + "airspeed_m_s"],
        np.rad2deg(data[prefix + "flight_path_rad"]),
        np.rad2deg(data[prefix + "roll_rad"]),
        "native",
    )


def nodes(x, t, kind):
    bank = -np.arctan2(x[:, 7], x[:, 8]) if kind == "sfc" else x[:, 7]
    return Trace(x[:, :3], t, x[:, 3], np.rad2deg(x[:, 5]), np.rad2deg(bank), kind)


def gates(ticks, goal, home):
    norms = lambda x: np.linalg.norm(x, axis=1)
    dim = 3
    d = norms(ticks[1:, :dim] - goal[:dim])
    hits = np.flatnonzero(d <= 2)
    gi = int(hits[0] + 1) if len(hits) else None
    dh = norms(ticks[gi + 1 :, :dim] - home[:dim]) if gi is not None else np.array([])
    hits_h = np.flatnonzero(dh <= 2)
    hi = int(gi + 1 + hits_h[0]) if len(hits_h) else None
    gd = max(0.0, min(d) - 2) if len(d) else np.nan
    hd = max(0.0, min(dh) - 2) if len(dh) else np.nan
    return dict(
        goal_tick=gi,
        home_tick=hi,
        goal_violation_m=gd,
        home_violation_m=hd,
        gate_violation_m=(gd if gi is None else hd),
    )


def penetration(p, boxes):
    """Max depth inside expanded AABBs on the piecewise-linear path (slab bisection)."""
    a, b = p[:-1], p[1:]
    low, high = np.minimum(a, b), np.maximum(a, b)
    best = 0.0
    for center, half in boxes:
        h = half + 3
        keep = np.all((high >= center - h + best) & (low <= center + h - best), axis=1)
        if not keep.any():
            continue
        start = a[keep] - center
        delta = b[keep] - a[keep]
        fixed = abs(delta) < 1e-14
        unit = np.where(fixed, 1, delta)
        lo, hi = best, np.min(h)
        for _ in range(34):
            depth = (hi + lo) / 2
            small = h - depth
            u, v = (-small - start) / unit, (small - start) / unit
            entry = np.maximum(0, np.max(np.where(fixed, -np.inf, np.minimum(u, v)), axis=1))
            leave = np.minimum(1, np.min(np.where(fixed, np.inf, np.maximum(u, v)), axis=1))
            hit = (entry <= leave) & np.all(~fixed | (abs(start) <= small), axis=1)
            if hit.any():
                lo = depth
            else:
                hi = depth
        best = max(best, lo)
    return best


def radius(p):
    a, b = np.diff(p[:, :2], axis=0)[:-1], np.diff(p[:, :2], axis=0)[1:]
    sides = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1)
    area2 = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    good = (sides > 0) & (area2 > 0)
    if not good.any():
        return np.inf
    return np.min(sides[good] / (2 * area2[good]))


def stats(traces, boxes):
    if not traces:
        return {}
    v = np.concatenate([t.v for t in traces])
    g = np.concatenate([t.gamma for t in traces])
    b = np.concatenate([t.bank for t in traces])
    r = min(radius(t.ticks() if t.kind == "native" else t.p) for t in traces)
    return dict(
        speed_min_m_s=v.min(),
        speed_max_m_s=v.max(),
        gamma_min_deg=g.min(),
        gamma_max_deg=g.max(),
        bank_absmax_deg=abs(b).max(),
        radius_min_m=r,
        obstacle_violation_m=max(penetration(t.p, boxes) for t in traces),
        speed_violation_m_s=max(0.0, 10 - v.min(), v.max() - 20),
        gamma_violation_deg=max(0.0, -5 - g.min(), g.max() - 25),
        bank_violation_deg=max(0.0, abs(b).max() - 50),
        radius_violation_m=max(0.0, 17 - r),
    )


def segment_distances(x, p):
    """Exact nearest segment. A midpoint Euclidean bound safely prunes candidates."""
    start = p[:-1]
    step = np.diff(p, axis=0)
    length = np.linalg.norm(step, axis=1)
    mid = start + step / 2
    tree = cKDTree(mid)
    upper = tree.query(x)[0]
    candidates = tree.query_ball_point(x, upper + length.max() / 2 + 1e-9)
    out = []
    for pos, idx in zip(x, candidates):
        delta = pos - start[idx]
        den = np.maximum(length[idx] ** 2, 1e-30)
        frac = np.clip(np.einsum("ij,ij->i", delta, step[idx]) / den, 0, 1)
        out.append(np.sqrt(np.min(np.sum((delta - frac[:, None] * step[idx]) ** 2, axis=1))))
    return np.asarray(out)


def tracking(actual, refs, goal_tick):
    data = {}
    all_errors = []
    cut = len(actual) if goal_tick is None else goal_tick + 1
    for name, points in [("outbound", actual[:cut]), ("inbound", actual[cut:])]:
        if len(points) == 0 or name not in refs:
            continue
        e = segment_distances(points, refs[name].p)
        all_errors.append(e)
        data.update(error_summary(name, e))
    if all_errors:
        data.update(error_summary("tracking", np.concatenate(all_errors)))
    return data


def error_summary(name, e):
    return {
        name + "_samples": len(e),
        name + "_rmse_m": np.sqrt(np.mean(e**2)),
        name + "_p95_m": np.quantile(e, 0.95),
        name + "_max_m": e.max(),
    }


METRICS = [
    "gate_violation_m",
    "obstacle_violation_m",
    "speed_violation_m_s",
    "gamma_violation_deg",
    "bank_violation_deg",
    "radius_violation_m",
]
