"""Rank checkpoints on validation maps and evaluate 200 test maps."""
import ctypes
import os
import sys
import time
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), 65535):
    raise ctypes.WinError()
from algorithms.common.data.environment import configure_planning_environment

configure_planning_environment()
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from .expert import OUT, ROOT, sha, write_json
from .model import FM_ODE_STEPS

from analysis.four_experiments import maps
from algorithms.common.data.map_data import MapData
from .planner import execute
from .provenance import verify_sources
from analysis.four_experiments import geometry as geo

read = lambda p: json.loads(p.read_bytes())
from scenes.expert_maps import load_task, mild_task
from training.scenarios import obstacle_arrays
from algorithms.common.rollout.replay import evaluate_trace


def verify_artifacts(folder, root, entry, *, generator="three_range_guides"):
    """Recompute ordered XYZ hits and constraints from the saved fine-grid flight."""
    from algorithms.common.constraints.task_gate import DIM

    assert DIM == 3
    planning = json.loads((folder / "prediction.json").read_bytes())
    assert planning["fm_ode_steps"] == FM_ODE_STEPS
    assert planning["generator"] == generator and planning["fm_samples"] == 1
    if planning["status"] != "complete":
        return {}
    task = load_task(root, entry)
    scene = task.scene
    bounds = np.array([scene.length_m, scene.width_m, scene.height_m])
    comparison = json.loads((folder / "comparison.json").read_bytes())
    assert planning["artifact_sha256"] == sha(folder / "prediction.npz")
    with (
        np.load(folder / "prediction.npz") as prediction,
        np.load(folder / "mjx_trace.npz") as flight,
    ):
        commands = prediction["controls"]
        assert np.array_equal(commands, flight["controls"])
        trace = {key: flight[key] for key in flight.files if key != "controls"}
    checked = evaluate_trace(
        trace,
        commands,
        task.goal_enu,
        task.start_enu,
        15.0,
        obstacle_arrays(task, len(scene.obstacles)),
        bounds,
        elapsed_s=comparison["elapsed_s"],
    )
    for key in (
        "success",
        "failures",
        "goal_tick",
        "home_tick",
        "physics_steps",
        "command_count",
        "samples",
        "physics_dt_s",
        "command_dt_s",
    ):
        assert checked[key] == comparison[key], (folder, key, checked[key], comparison[key])
    return dict(
        length_m=planning["length_m"],
        replay_length_m=checked["full_distance_m"],
        replay_steps=checked["physics_steps"],
    )


def validation_maps():
    root = OUT / "selection_maps"
    pairs = []
    for seed in range(910000, 910200):
        task = asdict(mild_task(seed, "test"))
        obs = list(task["scene"]["obstacles"])
        if len(obs) != 54:
            continue
        points = maps.locations(maps.columns(obs), 0.0)
        extra = maps.construct(task, points, np.random.default_rng(seed))
        if len(extra) != 18:
            continue
        small = json.dumps(task).encode()
        task["scene"]["obstacles"] = obs + extra
        dense = json.dumps(task).encode()
        maps.validate_pair(small, dense)
        for count, raw in ((54, small), (72, dense)):
            path = root / f"city{count}" / f"{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                assert path.read_bytes() == raw
            else:
                path.write_bytes(raw)
            pairs.append(
                (
                    count,
                    dict(
                        seed=seed, path=path.name, buildings=count, split="test", sha256=sha(path)
                    ),
                )
            )
        if len(pairs) == 8:
            return root, pairs
    raise RuntimeError("Could not construct the validation cohort")


def test_maps():
    seeds = maps.approved_seeds()
    entries = {
        count: json.loads((maps.OUT / f"city{count}/manifest.json").read_bytes())
        for count in (54, 72)
    }
    pairs = [(n, entries[n][i]) for i in range(len(seeds)) for n in (54, 72)]
    assert len(pairs) == 200 and len({entry["sha256"] for _, entry in pairs}) == 200
    return maps.OUT, pairs


def csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def trial(count, entry, *, output, checkpoint, source, epoch):
    seed = entry["seed"]
    root = source / f"city{count}"
    folder = output / f"city{count}" / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "prediction.json"
    comparison = folder / "comparison.json"
    plan = read(result) if result.exists() else None
    if plan is None or (plan["status"] == "complete" and not comparison.exists()):
        task = read(root / entry["path"])
        execute(
            MapData(root, entry),
            folder,
            np.array(task["goal_enu"]),
            np.array(task["start_enu"]),
            30.0,
            checkpoint,
        )
        plan = read(result)
    assert (plan["epoch"], plan["fm_ode_steps"], plan["gate"], plan["seed"]) == (
        epoch,
        FM_ODE_STEPS,
        "xyz_2m",
        42,
    )
    complete = plan["status"] == "complete"
    replay = read(comparison) if complete else None
    if replay:
        assert replay["planning"] == plan and replay["physics_steps"] == 25 * plan["arrival"]
    out, back = plan["nearest_m"]
    return dict(
        buildings=count,
        seed=seed,
        sha256=entry["sha256"],
        fm_ode_steps=FM_ODE_STEPS,
        outbound=out <= 2,
        planned=complete,
        verified=complete and replay["success"],
        reason=",".join(replay["failures"]) if complete else plan["reason"],
        seconds=plan["wall_s"],
        expanded=plan["expanded"],
        attempts=plan["attempts"],
        out_m=out,
        back_m=back,
        replay_s=replay["wall_s"] if complete else None,
        **plan["timing"],
    )


def run_cohort(src, pairs, dest, model, epoch, ident):
    dest.mkdir(parents=True, exist_ok=True)
    assert ident["maps"] == [e["sha256"] for _, e in pairs]
    if (dest / "identity.json").exists():
        assert json.loads((dest / "identity.json").read_bytes()) == ident
    write_json(dest / "identity.json", ident)
    print("start", time.ctime(), torch.cuda.is_available(), flush=True)
    rows = []
    for idx, (n, e) in enumerate(pairs):
        i = e["seed"]
        assert sha(src / f"city{n}" / e["path"]) == e["sha256"]
        rel = Path(f"city{n}") / str(i)
        f = dest / rel
        a = trial(n, e, output=dest, checkpoint=model, source=src, epoch=epoch)
        meta = json.loads((f / "prediction.json").read_bytes())
        assert all(
            meta[k] == ident[k] for k in ("dynamics", "state_size", "command_dt_s", "fm_ode_steps")
        )
        info = verify_artifacts(f, src / f"city{n}", e)
        complete = a["planned"] and a["seconds"] <= 30
        rp = rf = fine = delta = np.nan
        if a["planned"]:
            with np.load(f / "prediction.npz") as z, np.load(f / "mjx_trace.npz") as y:
                rp = geo.radius(z["trajectory_positions_enu"])
                rf = geo.radius(y["positions_enu"][::25])
                fine = geo.radius(y["positions_enu"])
                delta = np.linalg.norm(
                    z["trajectory_positions_enu"] - y["positions_enu"][::25], axis=1
                ).max()
            assert rp >= 17 - 1e-8
        ok = complete and a["verified"] and rf >= 17 - 1e-8
        rows.append(
            dict(
                count=n,
                seed=i,
                map_sha256=e["sha256"],
                complete=complete,
                feasible=ok,
                length_m=info.get("length_m") if complete else None,
                planning_s=a["seconds"],
                reason=a["reason"]
                or ("timeout" if not complete else "turn_radius" if not ok else ""),
                plan_radius=rp,
                flight_radius=rf,
                radius_4ms=fine,
                feasible_dense=ok and fine >= 17 - 1e-8,
                max_mjx_delta_m=delta,
                attempts=a["attempts"],
                expanded=a["expanded"],
                replay_s=a["replay_s"],
            )
        )
        df = pd.DataFrame(rows)
        csv(df, dest / "trials.csv")
        summary = df.groupby("count").agg(
            maps=("seed", "size"),
            planned=("complete", "sum"),
            feasible=("feasible", "sum"),
            dense=("feasible_dense", "sum"),
            planning_s=("planning_s", "mean"),
            length_m=("length_m", "mean"),
        )
        csv(summary.reset_index(), dest / "summary.csv")
        print("done", idx + 1, n, i, complete, ok, round(a["seconds"], 3), time.ctime(), flush=True)
    assert verify_sources(root, ident["files"]) and sha(model) == ident["model"]
    write_json(dest / "complete.json", dict(trials=sha(dest / "trials.csv"), maps=len(pairs)))
    return df


DEST = OUT
MANIFEST = OUT / "windows/manifest.json"
RULE = ["dense", "planned", "local_rate", "mean_time", "epoch"]
ASC = [False, False, False, True, True]


def inputs():
    torch.set_num_threads(2)
    val = validation_maps()
    test = test_maps()
    assert len(val[1]) == 8 and len(test[1]) == 200
    for k in ["sha256", "seed"]:
        assert not ({e[k] for n, e in val[1]} & {e[k] for n, e in test[1]})
    return val, test


def run(epoch, cohort, dest):
    folder = DEST / f"epoch{epoch:02}"
    model = folder / "model.pt"
    metrics = read(folder / "metrics.json")
    ck = torch.load(model, map_location="cpu", weights_only=True)
    assert ck["epoch"] == epoch and ck["window_digest"] == sha(MANIFEST)
    assert ck["loss_sha"] == sha(Path(__file__).with_name("objective.py"))
    assert metrics["sha256"] == sha(model)
    ident = read(ROOT / "analysis/sortieflow/cities/identity.json")
    assert verify_sources(root, ident["files"])
    ident.update(
        epoch=epoch,
        model=metrics["sha256"],
        window_digest=ck["window_digest"],
        maps=[e["sha256"] for n, e in cohort[1]],
    )
    print("epoch", epoch, dest, flush=True)
    frame = run_cohort(*cohort, dest, model, epoch, ident)
    v = metrics["validation"]
    return dict(
        epoch=epoch,
        model=metrics["sha256"],
        dense=int(frame.feasible_dense.sum()),
        planned=int(frame.complete.sum()),
        feasible100=int(frame.feasible.sum()),
        mean_time=float(frame.planning_s.mean()),
        endpoint=v["endpoint"]["rate"],
        local_rate=sum(v[k]["rate"] for k in ("15", "28", "40")) / 3,
        **{"hit_" + k: v[k]["rate"] for k in ("15", "28", "40")},
    )


import gc

if __name__ == "__main__":
    val, test = inputs()
    best = read(OUT / "winner.json")
    assert best["model"] == sha(OUT / "best.pt")
    if "select" in sys.argv:
        scores = pd.read_csv(OUT / "selection.csv")
        rows = scores.to_dict("records")
        for folder in sorted(OUT.glob("epoch[0-9]*")):
            if not (folder / "model.pt").is_file():
                continue
            epoch = int(folder.name[5:])
            rows = [r for r in rows if r["epoch"] != epoch]
            rows.append(run(epoch, val, OUT / f"epoch{epoch:02}/independent8"))
            gc.collect()
        ranked = pd.DataFrame(rows).sort_values(RULE, ascending=ASC)
        if ranked.epoch.max() <= scores.epoch.max():
            assert ranked.iloc[0].model == best["model"]
        else:
            csv(ranked, OUT / "candidate_scores.csv")
        print("Selected", ranked.iloc[0].to_dict())
    elif "test" in sys.argv:
        identity = read(ROOT / "analysis/sortieflow/cities/identity.json")
        assert identity["model"] == best["model"]
        run_cohort(*test, OUT / "evaluation", OUT / "best.pt", best["epoch"], identity)
    else:
        print("Verified", len(val[1]), len(test[1]), best)
