"""Reconstruct still-air body states on the 4 ms aircraft grid and verify saved flight."""

import os
import sys
import inspect
from pathlib import Path

root = Path(__file__).resolve().parents[2]

from algorithms.common.data.environment import configure_planning_environment

configure_planning_environment()
from .flight_metrics import HERE, TABLES, trace_path
from algorithms.common.rollout.flight_history import FlightHistory
from training.config import default_config
from training.commands import decode_commands
from dynamics.schur_100ms import G, H
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import json


def engine(model):
    ops = inspect.getclosurevars(model.tick).nonlocals

    def one(x, u):
        def advance(s, cmd):
            nxt = ops["step"](s, ops["prepare"](cmd))
            return nxt, jnp.stack(nxt[:10])

        return jax.lax.scan(advance, model.unpack(x), jnp.repeat(u, 25, axis=0))[1]

    return jax.jit(jax.vmap(one))


def angles_load(q, vel):
    # Scalar-first FLU-to-ENU attitude. Positive sideslip points to starboard.
    w, x, y, z = q.T
    forward = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)
    up = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
    right = np.cross(forward, up)
    u, v, b = [(d * vel).sum(1) for d in (forward, right, up)]
    acc = np.diff(vel, axis=0) / H
    acc[:, 2] += G
    return dict(
        alpha=np.rad2deg(np.arctan2(-b, u)),
        beta=np.rad2deg(np.arctan2(v, np.hypot(u, b))),
        nz=(acc * up[:-1]).sum(1) / G,
    )


def run():
    h = FlightHistory()
    simulate = engine(h.model)
    cfg = default_config()["commands"]
    df = pd.read_csv(TABLES / "intrusion.csv")
    result = []
    batch = 8
    length = int((df.steps.max() - 1) // 25)
    for i in range(0, len(df), batch):
        records = list(df.iloc[i : i + batch].itertuples())
        init = np.repeat(h.trims[4:5], batch, axis=0)
        u = np.zeros((batch, length, 3))
        saved = []
        for k, r in enumerate(records):
            task = json.loads(
                (
                    HERE.parent
                    / f"four_experiments/data/paired_maps/city{r.count}/maps/{r.seed}.json"
                ).read_bytes()
            )
            assert task["initial_speed"] == 15 and task["heading_rad"] == 0
            init[k, :3] = task["start_enu"]
            with np.load(trace_path(r.count, r.seed, r.method)) as z:
                controls = z["controls"]
                assert 25 * len(controls) + 1 == r.steps
                u[k, : len(controls)] = controls
                saved.append(
                    {
                        key: z[key]
                        for key in [
                            "positions_enu",
                            "airspeed_m_s",
                            "roll_rad",
                            "flight_path_rad",
                            "contact_count",
                        ]
                    }
                )
        paths = np.asarray(simulate(init, decode_commands(u, cfg)))
        for k, (r, z) in enumerate(zip(records, saved)):
            s = np.vstack((init[k, :10], paths[k, : r.steps - 1]))
            pos = z["positions_enu"]
            err = np.linalg.norm(s[:, :3] - pos, axis=1).max()
            values = dict(
                V=z["airspeed_m_s"],
                h=pos[:, 2],
                phi=np.rad2deg(z["roll_rad"]),
                gamma=np.rad2deg(z["flight_path_rad"]),
                **angles_load(s[:, 3:7], s[:, 7:10]),
            )
            assert all(np.isfinite(v).all() for v in values.values())
            record = dict(
                count=r.count,
                seed=r.seed,
                method=r.method,
                position_delta_m=err,
                contacts=int(z["contact_count"].max()),
            )
            for key, v in values.items():
                record[key + "_min"] = v.min()
                record[key + "_max"] = v.max()
            result.append(record)
        if i % 80 == 0 or len(result) == len(df):
            print(len(result), max(t["position_delta_m"] for t in result), flush=True)
    frame = pd.DataFrame(result)
    frame.to_csv(TABLES / "flight_extrema.csv", index=False)
    print(
        frame.groupby("method")
        .agg(
            {
                k: ("min" if k.endswith("_min") else "max")
                for k in frame
                if k not in ("method", "count", "seed")
            }
        )
        .to_string()
    )


def verify_contacts():
    from algorithms.common.rollout.equation_engine import make_kernel
    from algorithms.common.data.map_data import MapData

    file = TABLES / "flight_extrema.csv"
    df = pd.read_csv(file)
    df["replay"] = "Schur"
    for i, r in df[(df.contacts > 0) | (df.position_delta_m > 0.001)].iterrows():
        src = HERE.parent / f"four_experiments/data/paired_maps/city{r['count']}"
        entry = next(
            e for e in json.loads((src / "manifest.json").read_bytes()) if e["seed"] == r.seed
        )
        world = MapData(src, entry)
        env = world.engine.env
        step = make_kernel(env, native=True, full_observation=True)
        with np.load(trace_path(r["count"], r.seed, r.method)) as z:
            commands = np.asarray(decode_commands(z["controls"], env.config["commands"]))
            pos = z["positions_enu"]
        state = world.initial
        parts = []
        for cmd in commands:
            state, out = step(state, cmd[None])
            parts.append(
                np.column_stack(
                    [
                        np.asarray(out[k])[int(bool(parts)) :]
                        for k in ["positions_enu", "quaternion_frd_ned", "velocities_enu"]
                    ]
                )
            )
        s = np.vstack(parts)
        err = np.linalg.norm(s[:, :3] - pos, axis=1).max()
        print("native", r["count"], r.seed, err, flush=True)
        assert err < 0.001
        w, x, y, z = s[:, 3:7].T
        q = np.stack((-w - z, -x - y, -x + y, -w + z), 1) / np.sqrt(2)
        for k, v in angles_load(q, s[:, 7:10]).items():
            df.loc[i, k + "_min"] = v.min()
            df.loc[i, k + "_max"] = v.max()
        df.loc[i, "position_delta_m"] = err
        df.loc[i, "replay"] = "MJX"
    assert df.position_delta_m.max() < 0.001
    df.to_csv(file, index=False)


if __name__ == "__main__":
    run()
    verify_contacts()
