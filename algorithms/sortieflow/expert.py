"""Single-waypoint teachers from dynamics and geometry only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from algorithms.common.rollout.direct_100ms import Direct100msEngine
from training.config import default_config
from training.rollout import MJXTrainingEnvironment
from algorithms.common.constraints.batch_validation import _intersections
from algorithms.sortieflow.data import radius_condition
from algorithms.common.rollout.equation_engine import make_kernel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/fixed_wing_fm"
N = 32


class Physics:
    """Native free flight. Check scene geometry separately at every 4 ms interval."""

    def __init__(self):
        from dynamics.direct_100ms import Aircraft100ms

        cfg = default_config()
        cfg["rollout"].update(
            command_dt=0.1, horizon=10, execution_steps=10, episode_duration_s=1.0
        )
        cfg["physics"] = dict(cfg.get("physics", {}), dt=0.004, aero_integration="explicit")
        env = MJXTrainingEnvironment(cfg, composed=False)
        assert env.physics_steps == 25 and env.plant.dt == 0.004 and jax.config.x64_enabled
        self.quick = Aircraft100ms.from_env(env)
        self.trim = jax.device_get(
            jax.tree.map(
                lambda *a: jnp.stack(a),
                *(env._reset_one([0.0, 0.0, 30.0], 0.0, float(v)) for v in range(11, 20)),
            )
        )
        self.pack = jax.jit(jax.vmap(Aircraft100ms.from_native))
        self.native = jax.jit(jax.vmap(make_kernel(env, native=True, full_observation=True)))
        self.edge = edge_kernel(env)
        self.features = Direct100msEngine.features.__get__(self)

    def initial(self, speeds, xyz, yaw):
        state = jax.tree.map(lambda a: a[speeds - 11], self.trim)
        data = state.plant_state.data
        pos, vel = data.qpos.copy(), data.qvel.copy()
        w, x, y, z = pos[:, 3:7].copy().T
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        pos[:, 3:7] = np.stack([w * c - z * s, x * c - y * s, y * c + x * s, z * c + w * s], 1)
        pos[:, :3] = xyz
        vel[:, :2] = speeds[:, None] * np.stack([np.cos(yaw), np.sin(yaw)], 1)
        return state._replace(
            plant_state=state.plant_state._replace(data=data.replace(qpos=pos, qvel=vel)),
            origin_enu=xyz,
        )


def edge_kernel(env):
    # Preserve the full MJX state at first entry, even when the horizon continues.
    run = make_kernel(env, native=True, full_observation=True)

    def one(initial, commands, goal):
        def tick(carry, cmd):
            state, saved, found = carry
            state, tr = run(state, cmd[None])
            hit = jnp.linalg.norm(tr["positions_enu"][-1] - goal) <= 2
            saved = jax.tree.map(lambda a, b: jnp.where(hit & ~found, a, b), state, saved)
            return (state, saved, found | hit), tr

        (_, saved, _), tr = jax.lax.scan(tick, (initial, initial, jnp.bool_(False)), commands)
        return saved, jax.tree.map(
            lambda a: jnp.concatenate([a[0, :1], a[:, 1:].reshape((-1,) + a.shape[2:])]), tr
        )

    return jax.jit(jax.vmap(one))


def horizontal(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def corner_boxes(rng, route, count):
    """Place corners near the inside of design arcs; favor blocked direct chords."""
    selected = []
    for j in range(12, len(route) - 1, 16):
        if len(selected) == count:
            break
        arc = route[j : j + 17]
        chord = np.linspace(arc[0], arc[-1], 17)
        normal = chord[8, :2] - arc[8, :2]
        normal /= max(np.linalg.norm(normal), 1e-9)
        half = rng.uniform(8.1, 13.5, (12, 2))
        edge = arc[rng.integers(5, 12, 12), :2]
        centers = edge + np.sign(normal) * (half + rng.uniform(3.4, 5.2, (12, 1)))
        heights = rng.uniform(min(109.0, arc[8, 2] + 1), 110.0, 12)
        candidates = np.column_stack([centers, heights / 2, half, heights / 2])
        feasible = (abs(centers) + half < [345.0, 115.0]).all(1)
        gap = (abs(candidates[:, None, :3] - route) - candidates[:, None, 3:]).max(2).min(1)
        feasible &= gap > 3.25
        for box in selected:
            feasible &= (abs(centers - box[:2]) >= half + box[3:5] + 10).any(1)
        if feasible.any():
            direct = (abs(candidates[:, None, :3] - chord) - candidates[:, None, 3:]).max(2).min(1)
            selected.append(candidates[np.argmin(np.where(feasible, direct, np.inf))])
    return selected


def layout(rng, route, count, tight):
    """Sample nonoverlapping buildings before shooting, reserving a curved corridor."""
    gx, gy = np.meshgrid(np.linspace(-276, 276, 17), np.linspace(-90, 90, 6))
    xy = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-1.2, 1.2, (gx.size, 2))
    half = rng.uniform(8.1, 11, xy.shape)
    height = rng.uniform(12, 108, len(xy))
    boxes = np.column_stack([xy, height / 2, half, height / 2])
    gap = (abs(boxes[:, None, :3] - route[None]) - boxes[:, None, 3:]).max(2).min(1)
    special = corner_boxes(rng, route, count) if tight else []
    while True:
        allowed = gap > (3.3 if tight else 5.5)
        for box in special:
            allowed &= (abs(xy - box[:2]) >= half + box[3:5] + 10).any(1)
        if allowed.sum() + len(special) >= count:
            break
        if not special:
            raise ValueError("insufficient building slots")
        special.pop()
    order = rng.permutation(np.flatnonzero(allowed))
    result = np.vstack([np.asarray(special).reshape(-1, 6), boxes[order[: count - len(special)]]])
    # Jitter and resize ordinary footprints within nonoverlap and corridor bounds.
    for _ in range(4):
        trial = result.copy()
        trial[:, :2] += rng.uniform(-9, 9, (count, 2))
        trial[:, 3:5] = rng.uniform(8.1, 13.5, (count, 2))
        free = (abs(trial[:, None, :3] - route) - trial[:, None, 3:]).max(2).min(1) > 3.5
        free[: len(special)] = False
        free &= (abs(trial[:, :2]) < [285, 92]).all(1)
        for other in (result, trial):
            conflict = (
                abs(trial[:, None, :2] - other[:, :2]) < trial[:, None, 3:5] + other[:, 3:5] + 10
            ).all(2)
            np.fill_diagonal(conflict, False)
            free &= ~conflict.any(1)
        result[free] = trial[free]
    return result


def design(rng, kind, density):
    # The route is a kinematic design, independent of the rollout and its solver.
    turn = kind == "uturn"
    legs = 1 if kind == "single" else 3
    speeds = rng.integers(14, 17, N) if turn else rng.integers(11, 20, N)
    sign = rng.choice([-1.0, 1.0], N)
    yaw = rng.uniform(-np.pi, np.pi, N)
    warm = np.zeros((N, 12, 3))
    warm[:, :, 2] = speeds[:, None]
    warm[:, :, 0] = np.deg2rad(rng.uniform(-40, 40, N))[:, None]
    warm[:, :, 1] = np.deg2rad(rng.uniform(-2.8, 4.0, N))[:, None]
    if kind == "linked":
        warm[:, :, 0] *= 0.5
        warm[:, :, 1] *= 0.5
    if turn:
        warm[:, :, 0] = (sign * np.deg2rad(39))[:, None]
        warm[:, :, 1] = 0.0
    offsets = np.zeros((N, 3))
    offsets[:, 2] = rng.uniform(13, 104, N)
    start = offsets.copy()
    heading = yaw.copy()
    route = [start.copy()]
    for t in range(12):
        heading -= 0.1 * 9.81 * np.tan(warm[:, t, 0]) * min(t / 7, 1) / speeds
        offsets[:, :2] += 0.1 * speeds[:, None] * horizontal(heading)
        offsets[:, 2] += 0.1 * speeds * np.sin(warm[:, t, 1]) * min(t / 6, 1)
        route.append(offsets.copy())
    goals, banks = [], []
    for leg in range(legs):
        if turn:
            angle = -sign * rng.uniform(0.99, 1.14, N)
            radius = np.maximum(19.0, speeds**2 / (9.81 * np.tan(np.deg2rad(40))))
            travel = radius * abs(angle)
            slope = rng.uniform(-0.012, 0.012, N)
        else:
            band = rng.choice(4, N, p=[0.25, 0.30, 0.30, 0.15])
            low = np.choose(band, [10.0, 20.0, 32.0, 22.0])
            high = np.minimum(np.choose(band, [20.0, 32.0, 45.0, 45.0]), speeds * 2.88)
            travel = rng.uniform(np.minimum(low, high - 1), high)
            limit = travel / np.maximum(18.0, speeds**2 / 9.0)
            angle = rng.uniform(-0.83, 0.83, N) * limit
            edge = band == 3
            angle[edge] = sign[edge] * limit[edge] * 0.97
            if kind == "linked":
                travel = speeds * rng.uniform(1.75, 2.55, N)
                limit = travel / np.maximum(19.0, speeds**2 / 9.0)
                angle = sign * (-1) ** leg * limit * rng.uniform(0.12, 0.40, N)
            slope = rng.uniform(-0.058, 0.085, N)
            if kind == "linked":
                slope *= 0.45
        bank = -np.arctan(speeds**2 * angle / (travel * 9.81))
        banks.append(bank)
        for k in range(16):
            offsets[:, :2] += travel[:, None] / 16 * horizontal(heading + angle * (k + 0.5) / 16)
            offsets[:, 2] += travel * slope / 16
            route.append(offsets.copy())
        heading += angle
        goals.append(offsets.copy())
    route = np.stack(route, 1)
    lo, hi = route.min(1), route.max(1)
    shift = np.zeros_like(start)
    shift[:, :2] = rng.uniform([-268.0, -98.0] - lo[:, :2], [268.0, 98.0] - hi[:, :2])
    shift[:, 2] = np.maximum(0, 10 - lo[:, 2]) - np.maximum(0, hi[:, 2] - 110)
    low, high = np.array([(0, 30), (31, 54), (55, 72), (73, 90)])[density].T
    counts = rng.integers(low, high + 1, N)
    boxes = [
        layout(rng, line + delta, n, i % 3 != 0)
        for i, (line, delta, n) in enumerate(zip(route, shift, counts))
    ]
    return speeds, start + shift, yaw, warm, np.stack(goals) + shift, np.stack(banks), boxes


def gap_to_boxes(paths, boxes):
    gaps = np.full(paths.shape[:-1], 100.0)
    for i, scene in enumerate(boxes):
        if len(scene):
            offset = np.abs(paths[i, ..., None, :] - scene[:, :3]) - scene[:, 3:]
            gaps[i] = offset.max(-1).min(-1)
    return gaps


def shoot(physics, state, goal, previous, bank, boxes, rng):
    """Multi-start shooting with simultaneous lateral and vertical error corrections."""
    x = physics.features(state)
    delta = goal - x[:, :3]
    length = np.linalg.norm(delta[:, :2], axis=1)
    bearing = np.arctan2(delta[:, 1], delta[:, 0])
    normal = horizontal(bearing + np.pi / 2)
    duration = (length / x[:, 3]).clip(0.7, 3.0)
    slope = np.arctan2(delta[:, 2], length)
    angle = np.arctan2(np.sin(bearing - x[:, 4]), np.cos(bearing - x[:, 4]))
    steer = -np.arctan(2 * angle * x[:, 3] / (duration * 9.81))
    steer += (steer - x[:, 6]) * (0.4 / duration)
    ticks = np.arange(1, 31)
    phase = (ticks[None, None, :] * 0.1 / duration[:, None, None]).clip(0, 1)
    modes = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0])[None, :, None]
    roll = steer[:, None, None] + modes * (1 - 2 * phase) * 0.55
    roll[:, 3] = bank[:, None]
    pitch = slope[:, None, None] + np.array([0.0, 0.0, 0.0, 0.0, 0.09, -0.06])[None, :, None] * (
        1 - 2 * phase
    )
    speed = previous[:, None, None] + np.clip(
        (15 - previous[:, None, None]) * 0.3 + rng.uniform(-0.4, 0.4, (N, 6, 1)),
        -0.12 * ticks,
        0.25 * ticks,
    )
    initial = np.repeat(state, 6, 0)
    best = np.full((N, 6), np.inf)
    saved = np.zeros((N, 6, 30, 3))
    for iteration in range(3):
        cmd = np.stack(
            [roll.clip(-0.855, 0.855), pitch.clip(-0.086, 0.42), speed.clip(10.0, 20.0)], 3
        )
        path = np.asarray(physics.quick.rollout(initial, cmd.reshape(-1, 30, 3)))
        path = path[:, 1:].reshape(N, 6, 30, -1)
        error = goal[:, None, None] - path[:, :, :, :3]
        distance = np.linalg.norm(error, axis=3)
        k = distance.argmin(2)
        ix = (np.arange(N)[:, None], np.arange(6), k)
        end = physics.features(path[ix])
        gap = gap_to_boxes(path[:, :, :, :3], boxes)
        penalty = np.where(ticks <= k[:, :, None] + 1, np.maximum(4.0 - gap, 0.0), 0.0)
        score = (
            distance[ix] ** 2
            + 4 * penalty.max(2) ** 2
            + 0.12 * (end[:, :, 6] - bank[:, None]) ** 2
            + 0.1 * end[:, :, 7] ** 2
            + 0.05 * (np.diff(cmd, axis=2) ** 2).sum((2, 3))
            + 0.002 * k
        )
        keep = score < best
        saved[keep] = cmd[keep]
        best[keep] = score[keep]
        cross = (error[ix][:, :, :2] * normal[:, None]).sum(2)
        dt = (k + 1) * 0.1
        roll = (
            cmd[:, :, :, 0]
            - np.clip(cross / (4 * np.maximum(dt - 0.35, 0.55) ** 2), -0.42, 0.42)[:, :, None]
        )
        pitch = (
            cmd[:, :, :, 1]
            + np.clip(error[ix][:, :, 2] / np.maximum(length[:, None] - 6, 7), -0.1, 0.1)[
                :, :, None
            ]
        )
    rows = np.arange(N)
    selected = best.argmin(1)
    if np.array_equal(goal[-4:], goal[:4]):
        # Four repeated requests probe alternate solutions to the same gate.
        for i in range(4):
            ref = saved[i, selected[i]]
            spread = np.linalg.norm(saved[i - 4, :, :, 0] - ref[:, 0], axis=1)
            options = np.flatnonzero((spread > 0.75) & (best[i - 4] < 2.0))
            if len(options):
                selected[i - 4] = options[np.argmin(best[i - 4, options])]
    return saved[rows, selected], best[rows, selected], selected


def dense_valid(tr, boxes, stop):
    pos = tr["positions_enu"]
    speed, gamma, roll = (tr[k] for k in ("airspeed_m_s", "flight_path_rad", "roll_rad"))
    ok = (
        (speed >= 10)
        & (speed <= 20)
        & (gamma >= np.deg2rad(-5))
        & (gamma <= np.deg2rad(25))
        & (abs(roll) <= np.deg2rad(50))
        & (tr["contact_count"] == 0)
        & (abs(pos[:, :, 0]) <= 347)
        & (abs(pos[:, :, 1]) <= 117)
        & (pos[:, :, 2] > 3)
        & (pos[:, :, 2] < 117)
    )
    mask = np.arange(pos.shape[1]) <= stop[:, None] * 25
    valid = (ok | ~mask).all(1)
    for i in np.flatnonzero(valid):
        b = boxes[i]
        if len(b):
            scene = dict(centers=b[:, :3], half_sizes=b[:, 3:], mask=np.ones(len(b), bool))
            valid[i] = not _intersections(pos[i : i + 1], mask[i : i + 1], scene, 3.0)[0]
    return valid


def states_at_ticks(trace):
    t = {k: v[:, ::25] for k, v in trace.items()}
    vx, vy, _ = np.moveaxis(t["velocities_enu"], 2, 0)
    w, x, y, z = np.moveaxis(t["quaternion_frd_ned"], 2, 0)
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    roll = t["roll_rad"]
    p, q, r = np.moveaxis(t["angular_velocity_frd"], 2, 0)
    rate = p + np.tan(pitch) * (q * np.sin(roll) + r * np.cos(roll))
    return np.concatenate(
        [
            t["positions_enu"],
            np.stack(
                [t["airspeed_m_s"], np.arctan2(vy, vx), t["flight_path_rad"], roll, rate], axis=-1
            ),
        ],
        axis=2,
    )


def features_at_ticks(trace):

    return states_at_ticks(trace)


def generate(physics, rng, kind, density):
    speeds, start, yaw, warm, goals, banks, boxes = design(rng, kind, density)
    if kind == "single":
        for array in (speeds, start, yaw, warm, goals[0], banks[0], boxes):
            array[-4:] = array[:4]
    state = physics.initial(speeds, start, yaw)
    state, pre = jax.device_get(physics.native(state, warm))
    good = dense_valid(pre, boxes, np.full(N, 12))
    previous = warm[:, -1, 2]
    rows = []
    for goal, bank in zip(goals, banks):
        initial = np.asarray(physics.pack(state))
        cmd, cost, mode = shoot(physics, initial, goal, previous, bank, boxes, rng)
        state, trace = jax.device_get(physics.edge(state, cmd, goal))
        path = features_at_ticks(trace)
        distance = np.linalg.norm(path[:, 1:, :3] - goal[:, None], axis=2)
        k = np.where(distance <= 2.0, np.arange(1, 31), 31).min(1)
        velocity = np.diff(path[:, :, :2], axis=1)
        a, b = velocity[:, :-1], velocity[:, 1:]
        sides = (
            np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) * np.linalg.norm(a + b, axis=2)
        )
        radius = sides / np.maximum(
            2 * abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]), 1e-20
        )
        rmin = np.where(np.arange(2, 31) <= k[:, None], radius, np.inf).min(1)
        good &= (
            (k <= 30)
            & (rmin >= 17.0)
            & dense_valid(trace, boxes, k)
            & (gap_to_boxes(goal[:, None], boxes)[:, 0] > 3.0)
            & np.isfinite(path).all((1, 2))
            & (np.linalg.norm(goal - initial[:, :3], axis=1) > 2)
        )
        rows.append(
            dict(
                initial=initial,
                states=path,
                goal=goal,
                previous=previous,
                commands=cmd,
                tick=k,
                radius=rmin,
                mode=mode,
                score=cost,
                miss=distance.min(1),
            )
        )
        previous = cmd[np.arange(N), k.clip(max=30) - 1, 2]
    if kind == "uturn":
        yaw_end = rows[-1]["states"][np.arange(N), rows[-1]["tick"].clip(max=30), 4]
        change = yaw_end - rows[0]["states"][:, 0, 4]
        good &= abs(np.arctan2(np.sin(change), np.cos(change))) >= np.deg2rad(135)
    if kind == "single":
        for i in range(4):
            if good[i] and good[i - 4]:
                stop = min(rows[0]["tick"][i], rows[0]["tick"][i - 4])
                delta = (
                    rows[0]["states"][i, : stop + 1, :3] - rows[0]["states"][i - 4, : stop + 1, :3]
                )
                good[i - 4] = np.linalg.norm(delta, axis=1).max() > 0.45
    return rows, good, boxes, warm, start, yaw


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def audit(data):
    n = len(data["goal"])
    assert n == 600 and data["states"].shape == (n, 31, 8)
    assert all(np.isfinite(a).all() for a in data.values() if a.dtype.kind == "f")
    assert np.array_equal(np.bincount(data["kind"]), [300, 180, 120])
    assert np.array_equal(
        np.bincount(np.digitize(data["count"], [31, 55, 73])), [60, 180, 240, 120]
    )
    x = data["states"]
    cmd = data["commands"]
    tick = data["tick"]
    assert ((tick >= 1) & (tick <= 30)).all()
    distance = np.linalg.norm(x[:, :, :3] - data["goal"][:, None], axis=2)
    assert np.array_equal(np.where(distance <= 2.0, np.arange(31), 31).min(1), tick)
    assert (data["radius"] >= 17).all()
    rate = np.diff(cmd[:, :, 2], axis=1, prepend=data["previous"][:, None]) / 0.1
    assert (rate >= -1.50001).all() and (rate <= 5.00001).all()
    assert (abs(cmd[:, :, 0]) <= np.deg2rad(50)).all()
    assert (cmd[:, :, 1] >= np.deg2rad(-5)).all() and (cmd[:, :, 1] <= np.deg2rad(25)).all()
    assert (cmd[:, :, 2] >= 10).all() and (cmd[:, :, 2] <= 20).all()
    linked = np.flatnonzero(data["leg"] > 0)
    before = linked - 1
    assert np.array_equal(data["flight"][linked], data["flight"][before])
    assert np.allclose(x[linked, 0], x[before, tick[before]], atol=1e-8)
    assert np.allclose(data["previous"][linked], cmd[before, tick[before] - 1, 2])
    assert np.allclose(data["initial"][:, :3], x[:, 0, :3])
    assert np.allclose(data["condition"][:, :3], (data["goal"] - x[:, 0, :3]) / 30, atol=1e-6)


def build_shard(physics, split, index):
    folder = OUT / split / f"{index:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "expert.npz"
    marker = folder / "quality.json"
    if marker.exists():
        report = json.loads(marker.read_bytes())
        assert report["sha256"] == sha(path)
        return report
    seed = (710000 if split == "train" else 810000) + index
    rng = np.random.default_rng(seed)
    records = []
    stats = {}
    started = time.perf_counter()
    for kind_id, (kind, quota) in enumerate([("single", 300), ("linked", 60), ("uturn", 40)]):
        remaining = np.array([1, 3, 4, 2]) * quota // 10
        attempted = passed = 0
        for batch in range(100):
            if not remaining.any():
                break
            bands = rng.choice(4, N, p=remaining / remaining.sum())
            if kind == "single":
                bands[-4:] = bands[:4]
            rows, good, boxes, warm, start, yaw = generate(physics, rng, kind, bands)
            attempted += N
            passed += int(good.sum())
            for i in np.flatnonzero(good):
                if not remaining[bands[i]]:
                    continue
                remaining[bands[i]] -= 1
                scene = boxes[i]
                for leg, row in enumerate(rows):
                    record = {key: values[i] for key, values in row.items()}
                    cond = radius_condition(record["states"][0], record["goal"], False, scene)
                    record.update(
                        kind=kind_id,
                        count=len(scene),
                        leg=leg,
                        flight=seed * 100000 + kind_id * 10000 + batch * N + i,
                        scene=np.pad(scene, ((0, 90 - len(scene)), (0, 0))),
                        condition=np.pad(cond, (0, 13 + 90 * 7 - len(cond))),
                        warm=warm[i],
                        start=start[i],
                        yaw=yaw[i],
                    )
                    records.append(record)
        if remaining.any():
            raise RuntimeError((kind, remaining))
        stats[kind] = dict(attempted=attempted, passed=passed, retained=quota)
        print(split, index, kind, stats[kind], round(time.perf_counter() - started, 1), flush=True)
    data = {key: np.asarray([r[key] for r in records]) for key in records[0]}
    audit(data)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temp.replace(path)
    report = dict(
        split=split,
        index=index,
        seed=seed,
        n=len(records),
        sha256=sha(path),
        generator=sha(Path(__file__)),
        counts=stats,
        seconds=time.perf_counter() - started,
        physics="MuJoCo MJX free flight with swept geometry",
        dt=0.004,
        mean_miss_m=float(data["miss"].mean()),
        path=str(path.relative_to(OUT)),
    )
    write_json(marker, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=168)
    parser.add_argument("--validation", type=int, default=6)
    args = parser.parse_args()
    import msvcrt

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "generation.lock").open("a+b") as handle:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        print("generation", os.getpid(), args, flush=True)
        physics = Physics()
        manifest = {}
        for split, count in [("validation", args.validation), ("train", args.through)]:
            manifest[split] = []
            for i in range(count):
                manifest[split].append(build_shard(physics, split, i))
        write_json(OUT / f"manifest_{args.through}_{args.validation}.json", manifest)
        print("finished", args, flush=True)


if __name__ == "__main__":
    main()
