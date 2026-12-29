"""Run the moving-obstacle mission with scheduled plan switches."""

import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from .experiments_56 import (
    OUT,
    World,
    Solver,
    app,
    START,
    GOAL,
    DT,
    np,
    torch,
    obstacles,
    evaluate_trace,
    json,
    clearance,
    gl,
    Path,
)
from .locked_scenes import WEIGHT_SHA256, MAP_SHA256, MOTION_SHA256, RANKING_SHA256

from algorithms.sortieflow.local_replanning import SAFETY
from algorithms.sortieflow import obstacle

SEED = 42


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_locked_inputs():
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    assert (manifest["layout"], manifest["timing"], manifest["weights"], manifest["ranking"]) == (
        MAP_SHA256,
        MOTION_SHA256,
        WEIGHT_SHA256,
        RANKING_SHA256,
    )
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((OUT.parent / name).read_bytes()).hexdigest() == digest, name
    return len(manifest["sha256"])


def warm(solver, initial):
    # Reset the worker seed after compilation.
    sample = solver.search(solver.world.initial, World("dynamic").at(0.0))
    same = sample is not None and np.array_equal(sample["cmd"], initial["cmd"])
    torch.cuda.synchronize()
    torch.manual_seed(SEED)
    print("Warmup match with locked commands:", same, flush=True)
    return dict(**solver.last_search, same_as_locked=bool(same), warmup_only=True)


def save(solver, data, cfg, warm, DEST):
    tr, u, events, plans, clock, end, reason, split = data
    scene = World("dynamic")
    positions = tr["positions_enu"]
    valid = evaluate_trace(
        tr,
        app.normalized(u[None])[0],
        GOAL,
        START,
        15.0,
        obstacles(scene.base[~scene.dynamic]),
        solver.world.engine.bounds,
    )
    failures = ([reason] if reason else []) + valid["failures"]
    for every in (1, 25):
        p = positions[::every]
        if app.radius_failures(p[None], [len(p)])[0]:
            failures.append(f"turn_radius_{every * 4}ms")
    gaps = np.concatenate(
        [
            clearance(
                positions[i : i + 2000],
                scene.at(np.arange(i, min(len(positions), i + 2000)) * 0.004),
            )
            for i in range(0, len(positions), 2000)
        ]
    )
    dt = [(e["end_wall_s"] - e["tick"] * DT) for e in clock if "end_wall_s" in e]
    elapsed = len(u) / 10
    metrics = dict(
        success=not failures,
        failures=failures,
        trigger_count=len(events),
        switches=sum(e["actual_switch_s"] is not None for e in events),
        goal_s=split / 10 if split is not None else None,
        elapsed_s=elapsed,
        wall_s=end,
        max_tick_work_s=max(dt),
        missed_ticks=sum(t > DT for t in dt),
        max_command_lag_s=max(
            e["command_wall_s"] - e["tick"] * DT for e in clock if "command_wall_s" in e
        ),
        clearance_m=float(gaps.min()),
        distance_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
    )
    result = dict(
        metrics=metrics,
        events=events,
        budget=cfg,
        initial_search=warm,
        map=MAP_SHA256,
        motion=MOTION_SHA256,
        weights=WEIGHT_SHA256,
        verified=verify_locked_inputs(),
    )
    print(metrics, flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST / "flight.npz", **tr, commands=u, clearance=gaps)
    for i, proposal in plans.items():
        if proposal is not None:
            np.savez_compressed(DEST / f"candidate_{i:03d}.npz", **proposal)
    (DEST / "clock.json").write_text(json.dumps(clock), encoding="utf8")
    (DEST / "results.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    with (DEST / "events.csv").open("w", newline="", encoding="utf8") as f:
        fields = "event leg trigger_s target_id total_s projection_s search_s scheduled_s actual_switch_s expanded attempts search_status failure".split()
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)


def run(dest):
    from algorithms.sortieflow.replanning.staged import fly

    count = verify_locked_inputs()
    assert gl.DIM == 3 and gl.FM_ODE_STEPS == 2
    cfg = {"outbound": {"ticks": 9, "switch_s": 0.9}, "return": {"ticks": 18, "switch_s": 1.8}}
    initial_file = OUT / "dynamic_start.npz"
    initial = dict(np.load(initial_file))
    solver = Solver()
    assert solver.p.device == "cuda" and solver.p.engine.model.dt_s == 0.1
    assert solver.p.engine.model.physics_steps_per_command == 25
    if dest.exists():
        raise FileExistsError(dest)
    with ThreadPoolExecutor(max_workers=1) as pool:
        info = pool.submit(warm, solver, initial).result()
        dest.mkdir(parents=True)
        data = fly(solver, initial, cfg, pool, dest, World("dynamic"))
    save(solver, data, cfg, info, dest)
    check = dict(
        map_id=52008,
        seed=SEED,
        score=sha(obstacle.__file__),
        planner=sha(gl.__file__),
        initial=sha(initial_file),
        locked_count=count,
        safety_m=SAFETY,
        physics_dt_s=0.004,
    )
    (dest / "validation.json").write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parent / "repeat")
