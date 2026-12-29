"""Recheck every 3 s expert window without overwriting the original shards."""

import inspect
import json
import msvcrt
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from algorithms.common.data.environment import configure_planning_environment

configure_planning_environment()
import jax
import jax.numpy as jnp
from .expert import OUT, audit, dense_valid, sha, write_json
from algorithms.common.rollout.flight_history import FlightHistory
from .state_dynamics import flight_features

DEST = OUT / "windows"
SOURCE = OUT / "manifest_168_6.json"


def dense_engine(model):
    # Replay each 100 ms command at the physics time step.
    ops = inspect.getclosurevars(model.tick).nonlocals
    assert model.physics_steps_per_command == 25 and model.physics_dt_s == 0.004

    def one(x, commands):
        def advance(st, cmd):
            nxt = ops["step"](st, ops["prepare"](cmd))
            return nxt, jnp.stack(nxt[:13])

        _, y = jax.lax.scan(advance, model.unpack(x), jnp.repeat(commands, 25, axis=0))
        return flight_features(jnp.concatenate((x[None, :13], y)))

    return jax.jit(jax.vmap(one))


def min_radius(p):
    v = np.diff(p[:, :, :2], axis=1)
    a, b = v[:, :-1], v[:, 1:]
    norm = lambda t: np.linalg.norm(t, axis=2)
    return (
        norm(a)
        * norm(b)
        * norm(a + b)
        / np.maximum(2 * abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]), 1e-24)
    ).min(1)


def convert(entry, hist, replay):
    src = OUT / entry["path"]
    folder = DEST / "data" / entry["split"]
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / ("%04d.npz" % entry["index"])
    marker = out.with_suffix(".json")
    assert sha(src) == entry["sha256"]
    if marker.exists():
        rec = json.loads(marker.read_bytes())
        assert rec["source"] == entry["sha256"] and sha(out) == rec["sha256"]
        return rec
    with np.load(src) as z:
        d = dict(z)
    audit(d)
    x = hist.restore(d)
    path = np.concatenate(
        [
            np.asarray(replay(x[i : i + 100], d["commands"][i : i + 100]))
            for i in range(0, len(x), 100)
        ]
    )
    states = d["states"]
    mismatch = float(abs(path[:, ::25, :3] - states[:, :, :3]).max())
    assert mismatch < 0.001 and np.isfinite(path).all(), mismatch
    scene = [s[:n] for s, n in zip(d["scene"], d["count"])]
    tr = dict(
        positions_enu=path[:, :, :3],
        airspeed_m_s=path[:, :, 3],
        flight_path_rad=path[:, :, 5],
        roll_rad=path[:, :, 6],
        contact_count=np.zeros(path.shape[:2]),
    )
    valid = dense_valid(tr, scene, np.full(len(x), 30))
    r100 = min_radius(states)
    r4 = min_radius(path)
    goal = states[:, -1, :3]
    keep = valid & (r100 >= 17) & (r4 >= 17) & (np.linalg.norm(goal - x[:, :3], axis=1) > 2)
    cond = d["condition"].copy()
    cond[:, :3] = (goal - x[:, :3]) / 30
    with out.with_suffix(".part").open("wb") as fp:
        np.savez(
            fp,
            initial=x[keep],
            states=states[keep],
            goal=goal[keep],
            previous=d["previous"][keep],
            condition=cond[keep],
            index=np.flatnonzero(keep),
            flight=d["flight"][keep],
            radius100=r100[keep],
            radius4=r4[keep],
        )
    out.with_suffix(".part").replace(out)
    rec = dict(
        path=str(out.relative_to(OUT)),
        source=entry["sha256"],
        sha256=sha(out),
        n=int(keep.sum()),
        total=len(x),
        bad_state_or_scene=int((~valid).sum()),
        bad100=int((r100 < 17).sum()),
        bad4=int((r4 < 17).sum()),
        max_position_delta=mismatch,
    )
    write_json(marker, rec)
    return rec


def prepare():
    start = time.time()
    hist = FlightHistory()
    replay = dense_engine(hist.model)
    entries = json.loads(SOURCE.read_bytes())
    result = dict(source=sha(SOURCE))
    for split in ["validation", "train"]:
        rows = []
        for e in entries[split]:
            rows.append(convert(e, hist, replay))
            print(split, len(rows), rows[-1]["n"], round(time.time() - start, 1), flush=True)
        result[split] = rows
        print(
            split,
            {
                k: sum(r[k] for r in rows)
                for k in ["total", "n", "bad_state_or_scene", "bad100", "bad4"]
            },
            flush=True,
        )
    write_json(DEST / "manifest.json", result)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    with (DEST / "prepare.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        prepare()
