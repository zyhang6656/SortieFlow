"""Numerical settings and fixed-scene aircraft initialization."""

import os

import tempfile
from pathlib import Path


def configure_planning_environment():
    """Set the numerical backend while preserving the host's thread settings."""
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault(
        "JAX_COMPILATION_CACHE_DIR", str(Path(tempfile.gettempdir()) / "fixed_wing_fm_xla")
    )
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    return {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }


def flight_world(case):
    from types import SimpleNamespace

    import numpy as np
    from algorithms.common.rollout.native_engine import NativeEdgeEngine
    from scenes.scene_spec import ObstacleSpec, SceneSpec
    from training.config import default_config
    from training.rollout import MJXTrainingEnvironment
    from training.scenarios import TrainingTask

    cfg = default_config()
    cfg["rollout"].update(command_dt=0.1, horizon=10, execution_steps=10, episode_duration_s=1.0)
    obstacles = tuple(ObstacleSpec(**o) for o in case["obstacles"])
    task = TrainingTask(SceneSpec(obstacles=obstacles), tuple(case["start"]), tuple(case["goal"]))
    native = NativeEdgeEngine(MJXTrainingEnvironment(cfg, task=task, composed=True))
    initial = native.env._reset_one(task.start_enu, 0.0, 15.0)
    boxes = np.array(
        [[o.x_m, o.y_m, o.z_m, o.sx_m / 2, o.sy_m / 2, o.sz_m / 2] for o in obstacles]
    ).reshape(-1, 6)
    return SimpleNamespace(engine=native, initial=initial, boxes=boxes, task=task)

