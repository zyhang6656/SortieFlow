"""Ordinary-box city sampler: obstacle count is the only variable setting.

Accepted city54 generation entry point. All properties are
sampled before geometry-only acceptance, without local targets or later edits.
"""

import random
import numpy as np
from scenes.scene_spec import SceneSpec, ObstacleSpec, _clear_of_existing
from training.scenarios import TrainingTask


def generate_task(seed, count=54):
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("building count must be a positive integer")
    rng = random.Random(seed)
    start = tuple(
        (np.array([-320.0, 0.0, 30.0]) + np.random.default_rng(seed).normal(size=3) * 0.1).tolist()
    )
    goal = (300.0, 0.0, 30.0)
    rejections = []
    for attempt in range(256):
        buildings = []
        trials = []
        failed = None
        for slot in range(count):
            for trial in range(5000):
                x, y = rng.uniform(-285.0, 285.0), rng.uniform(-92.0, 92.0)
                sx, sy = rng.uniform(18.0, 30.0), rng.uniform(18.0, 30.0)
                if abs(x) <= 220 and abs(y) <= 45:
                    height = rng.uniform(60.0, 80.0)
                else:
                    u = rng.random()
                    low, high = (
                        (10.0, 30.0) if u < 0.25 else (40.0, 70.0) if u < 2 / 3 else (80.0, 110.0)
                    )
                    height = rng.uniform(low, high)
                o = ObstacleSpec("box", x, y, height / 2, sx, sy, height, f"building_{slot:02d}")
                if not _clear_of_existing(o, buildings, 10.0):
                    continue
                q = np.abs(np.array([start, goal]) - [x, y, height / 2]) - [
                    sx / 2 + 3.0,
                    sy / 2 + 3.0,
                    height / 2 + 3.0,
                ]
                if not np.all(np.any(q > 0, axis=1)):
                    continue
                buildings.append(o)
                trials.append(trial + 1)
                break
            else:
                failed = dict(attempt=attempt, slot=slot)
                break
        if failed is not None:
            rejections.append(failed)
            continue
        task = TrainingTask(
            SceneSpec(obstacles=tuple(buildings), seed=seed),
            start,
            goal,
            initial_speed=15.0,
            heading_rad=0.0,
            seed=seed,
            split="test",
        )
        task.validate()
        return task, dict(
            seed=seed,
            building_count=count,
            whole_map_attempts=attempt + 1,
            placement_trials=trials,
            geometric_restarts=rejections,
            no_post_generation_edits=True,
            no_planning_filter=True,
        )
    raise RuntimeError(
        f"Geometry generation exhausted256 map attempts for seed{seed},count{count}."
    )
