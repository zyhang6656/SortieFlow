"""Horizontal circumradius on the 100 ms command grid."""
import numpy as np
from algorithms.common.constraints.limits import FixedWingPlanningConstraints

LIMIT = FixedWingPlanningConstraints().minimum_turn_radius_m


def radius_failures(points, lengths):
    """One flag per batch item. lengths counts valid positions, including start."""
    xy = np.asarray(points, dtype=np.float64)[..., :2]
    moves = np.diff(xy, axis=1)
    a, b = moves[:, :-1], moves[:, 1:]
    cross = a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    def norm2(v):
        return v[..., 0]**2 + v[..., 1]**2
    # Avoid division for collinear triples. Only test the executed prefix.
    bad = norm2(a)*norm2(b)*norm2(a+b) < (2*LIMIT*cross)**2
    mask = np.arange(2, xy.shape[1]) < np.asarray(lengths)[:, None]
    return (bad & mask).any(axis=1)


def filter_extensions(traces, parents, last, reasons, size):
    ids = np.flatnonzero(reasons[:size] == '')
    if not len(ids):
        return
    p = traces['positions_enu']
    points = np.empty((len(ids), p.shape[1]+2, 2), dtype=np.float64)
    points[:, 2:] = p[ids, :, -1, :2]
    points[:, 1] = p[ids, 0, 0, :2]
    for row, i in enumerate(ids):
        edges = parents[i].edges
        # Duplicating the root makes the first (missing) triple collinear.
        points[row, 0] = edges[-1]['trace']['positions_enu'][-2, :2] if edges else points[row, 1]
    rejected = radius_failures(points, last[ids]+3)
    reasons[ids[rejected]] = 'turn_radius'
