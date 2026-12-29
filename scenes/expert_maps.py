"""City maps for waypoint supervision."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from scenes.count_city_scene import generate_task
from scenes.scene_spec import ObstacleSpec, SceneSpec
from training.scenarios import TrainingTask


def mild_task(seed, split):
    task, _ = generate_task(seed)
    x, y, z = task.start_enu
    kept = []
    for original in task.scene.obstacles:
        o = replace(original, sx_m=original.sx_m * 0.9, sy_m=original.sy_m * 0.9)
        in_departure = (
            o.x_m + o.sx_m / 2 + 3 >= x
            and o.x_m - o.sx_m / 2 - 3 <= x + 45
            and abs(o.y_m - y) <= o.sy_m / 2 + 3
            and abs(o.z_m - z) <= o.sz_m / 2 + 3
        )
        if not in_departure:
            kept.append(o)
    return replace(task, scene=replace(task.scene, obstacles=tuple(kept)), split=split)


def freeze_maps(root):
    root = Path(root)
    (root / "maps").mkdir(parents=True, exist_ok=True)
    entries = []
    for split, seeds in [
        ("train", range(1000, 1040)),
        ("validation", range(2000, 2010)),
        ("test", range(3000, 3010)),
    ]:
        for seed in seeds:
            task = mild_task(seed, split)
            obj = asdict(task)
            path = root / "maps" / f"{seed}.json"
            raw = json.dumps(obj, indent=2).encode()
            if path.exists() and path.read_bytes() != raw:
                raise ValueError(f"frozen map changed: {seed}")
            path.write_bytes(raw)
            entries.append(
                dict(
                    seed=seed,
                    split=split,
                    path=str(path.relative_to(root)).replace(chr(92), "/"),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    buildings=len(task.scene.obstacles),
                )
            )
    (root / "manifest.json").write_text(json.dumps(entries, indent=2))
    return entries


def load_task(root, entry):
    raw = (root / entry["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    task = json.loads(raw)
    scene = task.pop("scene")
    scene["obstacles"] = tuple(ObstacleSpec(**o) for o in scene["obstacles"])
    for k in ("start_enu", "goal_enu"):
        task[k] = tuple(task[k])
    task = TrainingTask(scene=SceneSpec(**scene), **task)
    task.validate()
    return task
