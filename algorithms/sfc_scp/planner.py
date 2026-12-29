"""SFC-SCP planner and planning time budget."""

import json
import multiprocessing as mp
from time import perf_counter
import numpy as np
from algorithms.common.data.io import write
from .corridor import REFERENCE_CLEARANCE_M, REQUIRED_CLEARANCE_M

REFERENCE_MARGINS = (REFERENCE_CLEARANCE_M,)


def geometry(task):
    scene = task["scene"]
    boxes = np.array(
        [
            [o["x_m"], o["y_m"], o["z_m"], o["sx_m"] / 2, o["sy_m"] / 2, o["sz_m"] / 2]
            for o in scene["obstacles"]
        ]
    )
    bounds = np.array([scene["length_m"], scene["width_m"], scene["height_m"]])
    return boxes, bounds


def plan(task, folder, ready, margins=REFERENCE_MARGINS):
    from algorithms.sfc_scp.sas import roundtrip
    from algorithms.sfc_scp.scp import optimize

    boxes, bounds = geometry(task)
    obstacles = dict(centers=boxes[:, :3], half_sizes=boxes[:, 3:], mask=np.ones(len(boxes), bool))
    ready.set()
    started = perf_counter()
    from algorithms.common.search.geometry import segments_clear

    attempts = []
    for margin in margins:
        attempt_start = perf_counter()
        stage = "sas"
        write(folder / "active_stage.json", dict(stage=stage, margin=margin, attempts=attempts))
        try:
            parts = roundtrip(
                task["start_enu"],
                task["goal_enu"],
                task["heading_rad"],
                obstacles,
                bounds,
                margin=margin,
            )
            np.savez_compressed(folder / "sas.npz", outbound=parts[0], inbound=parts[1])
            stage = "scp"
            write(folder / "active_stage.json", dict(stage=stage, margin=margin, attempts=attempts))
            trajectory = optimize(
                parts, boxes, bounds, task["initial_speed"], task["heading_rad"], margin=margin
            )
            if not segments_clear(
                trajectory["nodes"][:, :3],
                obstacles,
                bounds,
                max(REQUIRED_CLEARANCE_M, margin - 1e-6),
            ):
                raise ValueError("reference_segment_clearance")
            np.savez_compressed(folder / "trajectory.npz", **trajectory)
            result = dict(status="complete")
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            result = dict(status="failed", stage=stage, reason=str(exc))
        attempts.append(
            dict(result, reference_clearance_m=margin, wall_s=perf_counter() - attempt_start)
        )
        if result["status"] == "complete":
            break
    write(
        folder / "planning.json",
        dict(
            result, reference_clearance_m=margin, attempts=attempts, wall_s=perf_counter() - started
        ),
    )


def timed_plan(task, folder, margins=REFERENCE_MARGINS):
    context = mp.get_context("spawn")
    ready = context.Event()
    worker = context.Process(target=plan, args=(task, folder, ready, margins))
    worker.start()
    while not ready.wait(0.1):
        if not worker.is_alive():
            raise RuntimeError("planner failed to initialize")
    worker.join(300.0)
    if worker.is_alive():
        worker.terminate()
        worker.join()
        state = json.loads((folder / "active_stage.json").read_bytes())
        write(
            folder / "planning.json",
            dict(
                status="failed",
                reason="wall_time_limit",
                stage=state["stage"],
                reference_clearance_m=state["margin"],
                attempts=state["attempts"],
                wall_s=300.0,
            ),
        )
    elif worker.exitcode:
        raise RuntimeError(f"planner exited with code {worker.exitcode}")
    return json.loads((folder / "planning.json").read_bytes())
