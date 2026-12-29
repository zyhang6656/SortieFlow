"""Flight envelope and swept penetration of 3 m inflated axis-aligned boxes."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from .experiment_paths import OUTPUT

TABLES = OUTPUT / "tables"


def intrusion(points, centers, half_extents, inflation=3.0):
    """Compute the maximum penetration depth along each segment."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite ENU positions")
    if len(p) == 1:
        p = np.repeat(p, 2, axis=0)
    lo = np.minimum(p[:-1], p[1:])
    hi = np.maximum(p[:-1], p[1:])
    best = 0.0
    for c, h in zip(centers, half_extents, strict=True):
        lower, upper = c - h - inflation, c + h + inflation
        ids = np.flatnonzero((hi[:, 0] > lower[0] + best) & (lo[:, 0] < upper[0] - best))
        for axis in (1, 2):
            ids = ids[(hi[ids, axis] > lower[axis] + best) & (lo[ids, axis] < upper[axis] - best)]
        if not len(ids):
            continue
        # Inside a box the signed inward depth is the minimum of six affine
        # distances. Its maximum is at an endpoint or a face-distance tie.
        x = p[ids]
        v = p[ids + 1] - x
        a = np.column_stack((x - lower, upper - x))
        b = np.column_stack((v, -v))
        best = max(best, a.min(1).max(), (a + b).min(1).max())
        for i in range(1, 6):
            for j in range(i):
                dv = b[:, i] - b[:, j]
                t = np.divide(a[:, j] - a[:, i], dv, out=np.zeros(len(a)), where=dv != 0)
                active = (t > 0) & (t < 1)
                if active.any():
                    best = max(best, (a[active] + t[active, None] * b[active]).min(1).max())
    return float(best)


def envelope(values, limits):
    if set(values) != set(limits) or set(limits) != set(
        ("V", "h", "phi", "gamma", "alpha", "beta", "nz")
    ):
        raise ValueError("All seven flight variables and bounds are required")
    raw, scaled = {}, {}
    for name, (low, high) in limits.items():
        series = np.asarray(values[name])
        if not (
            np.isfinite([low, high]).all()
            and low < high
            and series.size
            and np.isfinite(series).all()
        ):
            raise ValueError(name)
        raw[name] = float(max(0, low - series.min(), series.max() - high))
        scaled[name] = raw[name] / (high - low)
    return raw, max(scaled.values())


def trace_path(count, seed, method):
    route = Path(f"city{count}") / str(seed)
    if method == "FM":
        return ROOT / "analysis/sortieflow/cities" / route / "mjx_trace.npz"
    if method in ("JITEP", "SAS*+JITEP"):
        return HERE.parent / "four_experiments/data/baselines" / route / "JITEP/flight.npz"
    return (
        HERE.parent
        / "four_experiments/data/baselines"
        / route
        / method
        / ("flight.npz" if method == "SFC" else "trajectory.npz")
    )


def measure():
    df = pd.read_csv(TABLES / "trials.csv")
    results = []
    for r in df[df.complete & (df.method == "FM")].itertuples():
        task = json.loads(
            (
                HERE.parent / f"four_experiments/data/paired_maps/city{r.count}/maps/{r.seed}.json"
            ).read_bytes()
        )
        boxes = np.array(
            [
                [o[k + "_m"] for k in ("x", "y", "z", "sx", "sy", "sz")]
                for o in task["scene"]["obstacles"]
            ]
        )
        assert len(boxes) == r.count
        with np.load(trace_path(r.count, r.seed, r.method)) as z:
            p = z["positions_enu"]
            mid = intrusion(p, boxes[:, :3], boxes[:, 3:] / 2)
            hits = np.flatnonzero(np.linalg.norm(p[::25] - task["goal_enu"], axis=1) <= 2)
            reached = bool(
                len(hits)
                and np.any(np.linalg.norm(p[::25][hits[0] + 1 :] - task["start_enu"], axis=1) <= 2)
            )
            results.append(
                dict(
                    count=r.count,
                    seed=r.seed,
                    method=r.method,
                    feasible=r.feasible,
                    reached=reached,
                    steps=len(p),
                    MID_m=mid,
                )
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    frame = measure()
    frame.to_csv(TABLES / "intrusion.csv", index=False)
    print(
        frame.groupby(["count", "method"]).agg(
            n=("seed", "size"),
            reached=("reached", "sum"),
            mean=("MID_m", "mean"),
            maximum=("MID_m", "max"),
            intrusions=("MID_m", lambda s: (s > 0).sum()),
        )
    )
