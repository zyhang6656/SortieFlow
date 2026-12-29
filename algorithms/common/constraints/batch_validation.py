"""Dense prefix checks for a batch of already simulated candidate controls."""

import numpy as np
from algorithms.common.constraints.task_gate import DIM

from algorithms.common.constraints.limits import FixedWingPlanningConstraints


def _intersections(positions, sample_mask, obstacles, margin):
    active = np.asarray(obstacles["mask"], bool)
    centers = np.asarray(obstacles["centers"])[active]
    half_sizes = np.asarray(obstacles["half_sizes"])[active] + margin
    low, high = centers - half_sizes, centers + half_sizes
    rejected = np.zeros(len(positions), bool)
    # Broad phase uses the entire prefix's bounding box, including its endpoints.
    smallest = np.min(np.where(sample_mask[..., None], positions, np.inf), axis=1)
    largest = np.max(np.where(sample_mask[..., None], positions, -np.inf), axis=1)
    pairs = np.all((largest[:, None] >= low) & (smallest[:, None] <= high), axis=2)
    # Limit temporary storage when many boxes overlap the same prefix.
    owners, boxes = np.nonzero(pairs)
    for start in range(0, len(owners), 32):
        owner, box = owners[start : start + 32], boxes[start : start + 32]
        a = positions[owner, :-1]
        delta = positions[owner, 1:] - a
        parallel = np.abs(delta) < 1e-12
        lo, hi = low[box, None], high[box, None]
        t1 = np.divide(lo - a, delta, out=np.zeros_like(a), where=~parallel)
        t2 = np.divide(hi - a, delta, out=np.zeros_like(a), where=~parallel)
        inside = (a >= lo) & (a <= hi)
        enter = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(
            axis=2
        )
        leave = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(
            axis=2
        )
        cross = (np.maximum(enter, 0.0) <= np.minimum(leave, 1.0)) & sample_mask[owner, 1:]
        rejected[owner[cross.any(axis=1)]] = True
    return rejected


def first_entry(ends, targets):
    """First zero-based command index inside the configured gate, or the horizon."""
    inside = np.linalg.norm(ends - targets[:, None, : ends.shape[-1]], axis=2) <= 2.0
    return np.where(inside.any(axis=1), inside.argmax(axis=1), ends.shape[1])


def prefix_reasons(
    traces,
    controls,
    points,
    aims,
    previous,
    engine,
    *,
    capture_steps=None,
    actual_endpoint=False,
    prefix_indices=None,
):
    n, horizon, _ = controls.shape
    ends = traces["positions_enu"][:n, :, -1, :DIM]
    hit = first_entry(ends, points) if prefix_indices is None else np.asarray(prefix_indices)
    gate = first_entry(ends, aims)
    if actual_endpoint:
        # Stop at the mission gate or use the complete command horizon.
        last = np.minimum(gate, horizon - 1)
        hit = np.where(hit <= last, hit, horizon)
    if capture_steps is not None:
        # One-based command steps, with zero for candidates that never entered.
        capture_steps.append(np.where(hit < horizon, hit + 1, 0).tolist())
    if actual_endpoint:
        hit = last
        reasons = np.full(n, "", dtype=object)
    else:
        reasons = np.where(gate < hit, "mission_gate", np.where(hit == horizon, "miss", "")).astype(
            object
        )
    ids = np.flatnonzero(reasons == "")
    if not len(ids):
        return hit, reasons

    def dense(v):
        data = v[ids]
        tail = data[:, 1:, 1:].reshape((len(ids), -1) + data.shape[3:])
        return np.concatenate((data[:, 0], tail), axis=1)

    tr = {k: dense(v) for k, v in traces.items()}
    p = tr["positions_enu"]
    tick_mask = np.arange(horizon) <= hit[ids, None]
    stride = traces["positions_enu"].shape[2] - 1
    mask = np.arange(p.shape[1]) <= (hit[ids, None] + 1) * stride
    finite = np.ones_like(mask)
    for val in tr.values():
        finite &= np.isfinite(val).reshape(len(ids), mask.shape[1], -1).all(axis=2)
    limits = FixedWingPlanningConstraints()
    v, g, bank = tr["airspeed_m_s"], tr["flight_path_rad"], tr["roll_rad"]
    bounds = np.asarray(engine.bounds)
    ok = (
        finite
        & (v >= limits.speed_min_m_s)
        & (v <= limits.speed_max_m_s)
        & (np.abs(bank) <= limits.roll_max_rad)
        & (g >= limits.flight_path_min_rad)
        & (g <= limits.flight_path_max_rad)
        & (tr["contact_count"] == 0)
        & (p[:, :, 2] > 3.0)
        & (p[:, :, 2] < 120.0)
        & (p[:, :, 2] < bounds[2] - 3.0)
        & (np.abs(p[:, :, :2]) <= bounds[:2] / 2 - 3.0).all(axis=2)
    )
    u = controls[ids]
    speed = limits.speed_min_m_s + (u[:, :, 2] + 1.0) * 0.5 * (
        limits.speed_max_m_s - limits.speed_min_m_s
    )
    rates = np.diff(speed, axis=1, prepend=previous[ids, None]) / engine.period
    command_ok = (
        (np.abs(u) <= 1.0 + 1e-12).all(axis=2)
        & (rates >= limits.accel_min_m_s2)
        & (rates <= limits.accel_max_m_s2)
    )
    rejected = ((~ok) & mask).any(axis=1) | ((~command_ok) & tick_mask).any(axis=1)
    remaining = np.flatnonzero(~rejected)
    if len(remaining):
        rejected[remaining] = _intersections(p[remaining], mask[remaining], engine.obstacles, 3.0)
    reasons[ids[rejected]] = "constraints"
    return hit, reasons
