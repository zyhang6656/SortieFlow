"""Run each baseline once per map and record the plan and flight."""

import argparse
import ctypes
import json
import os
import subprocess
import sys

from .maps import OUT as SOURCE, ROOT, COUNTS, approved_seeds

OUT = SOURCE.parents[1] / "repeat"
sys.path.insert(0, str(ROOT))

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from algorithms.common.data.environment import configure_planning_environment
from algorithms.common.data.io import digest, write
from algorithms.sfc_scp.planner import timed_plan

configure_planning_environment()
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def trial(count, seed, method):
    from analysis.four_experiments.reference import geo, inputs, reference
    from algorithms.sfc_scp.tracking import track_roundtrip
    from algorithms.sas_jitep.tracking import track_jitep_plan
    from algorithms.common.data.map_data import MapData

    root = SOURCE / f"city{count}"
    entry = next(e for e in read(root / "manifest.json") if e["seed"] == seed)
    path = root / entry["path"]
    assert digest(path) == entry["sha256"]
    task = read(path)
    folder = OUT / f"city{count}" / str(seed) / method
    folder.mkdir(parents=True, exist_ok=True)
    goal, home = np.array(task["goal_enu"]), np.array(task["start_enu"])
    world = None
    spline = None
    replay = None
    assert method in ("Spline", "SFC", "JITEP")
    if method in ("SFC", "JITEP"):
        if method == "SFC" and (folder / "planning.json").exists():
            planning = read(folder / "planning.json")
        elif method == "SFC":
            planning = timed_plan(task, folder)
        else:
            from algorithms.sas_jitep.planner import NativeJITEPPlanner
            from algorithms.common.data.trajectory_io import save_result

            world = MapData(root, entry)
            planner = NativeJITEPPlanner(world.engine, rolling_lookahead_m=25.0)
            planner.warmup(world.initial, goal)
            planning = save_result(folder, "planning", planner.search(world.initial, goal, 300.0))
        plan = folder / ("trajectory.npz" if method == "SFC" else "planning.npz")
        trace = folder / "flight.npz"
        if planning["status"] == "complete" and planning["wall_s"] <= 300:
            world = world or MapData(root, entry)
            if method == "JITEP":
                with np.load(plan) as route:
                    replay, arrays = track_jitep_plan(world, route)
            else:
                replay, arrays = track_roundtrip(
                    world, *inputs(plan, method, goal, home), lookahead_m=25.0
                )
            np.savez_compressed(trace, **arrays)
            write(folder / "flight.json", replay)
    else:
        from algorithms.a_b_spline.optimizer import Aircraft, Settings
        from algorithms.a_b_spline.planner import run_round_trip
        from algorithms.a_b_spline.aircraft import FlightModel

        world = MapData(root, entry)
        env = world.engine.env
        commands = env.config["commands"]
        aircraft = Aircraft.from_airframe(
            FlightModel.calibrate(env.mass, commands, gamma_enabled=world.task.gamma_enabled),
            commands,
        )
        planning, replay, arrays = run_round_trip(
            world.boxes,
            world.engine.bounds,
            home,
            goal,
            task["heading_rad"],
            task["initial_speed"],
            aircraft,
            world=world,
            settings=Settings(safety_radius_m=6.0),
            budget_s=300.0,
        )
        plan = trace = folder / "trajectory.npz"
        np.savez_compressed(plan, **arrays)
        spline = dict(planning=planning, replay=replay)
        write(folder / "planning.json", spline)
    complete = (
        planning["planned_legs"] == 2 if method == "Spline" else planning["status"] == "complete"
    ) and planning["wall_s"] <= 300.0
    if complete:
        refs = reference(plan, method, goal, home, spline)
        if len(refs) != 2 or any(
            np.linalg.norm(refs[name].p[-1, :3] - target) > 2
            for name, target in [("outbound", goal), ("inbound", home)]
        ):
            complete = False
            planning["reason"] = "3d_planning_gate_miss"
    row = dict(
        gate="xyz_2m",
        count=count,
        seed=seed,
        method=("SAS*+JITEP" if method == "JITEP" else method),
        map_sha256=entry["sha256"],
        complete=complete,
        feasible=False,
        planning_s=planning["wall_s"],
        reason=planning.get("reason"),
        length_m=None,
    )
    if complete:
        if replay is None or not trace.exists():
            raise RuntimeError(f"Flight evidence missing for {folder}")
        refs = reference(plan, method, goal, home, spline)
        row["length_m"] = sum(
            float(np.linalg.norm(np.diff(r.p, axis=0), axis=1).sum()) for r in refs.values()
        )
        boxes = [
            (
                np.array([o[k + "_m"] for k in "xyz"]),
                np.array([o["s" + k + "_m"] for k in "xyz"]) / 2,
            )
            for o in task["scene"]["obstacles"]
        ]
        with np.load(trace) as z:
            actual = geo.raw(z, "", 0.004)
        stats = geo.stats([actual], boxes) | geo.gates(actual.ticks(), goal, home)
        row["feasible"] = bool(
            replay["success"]
            and stats["home_tick"] is not None
            and all(stats[k] <= 1e-8 for k in geo.METRICS)
        )
        row.update({k: stats[k] for k in geo.METRICS})
        row["flight_failures"] = replay.get("failures", [])
    write(folder / "result.json", row)
    print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial", nargs=3)
    args = p.parse_args()
    kernel = ctypes.windll.kernel32
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(
        ctypes.c_void_p(-1), int(os.environ.get("TRIAL_MASK", "255"))
    ):
        raise ctypes.WinError()
    seeds = approved_seeds()
    if args.trial:
        count, seed, method = args.trial
        if int(count) not in COUNTS or int(seed) not in seeds:
            raise ValueError("Trial outside verified cohort")
        trial(int(count), int(seed), method)
        return
    for seed in [4105] + [v for v in seeds if v != 4105]:
        for count in COUNTS:
            for method in ("Spline", "SFC", "JITEP"):
                folder = OUT / f"city{count}" / str(seed) / method
                if (folder / "result.json").exists():
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                print(count, seed, method, flush=True)
                with (folder / "trial.log").open("a", encoding="utf-8") as stream:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "analysis.four_experiments.baselines",
                            "--trial",
                            str(count),
                            str(seed),
                            method,
                        ],
                        cwd=ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )


if __name__ == "__main__":
    main()
