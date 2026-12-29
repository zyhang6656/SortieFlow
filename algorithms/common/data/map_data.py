"""Load a test map and initialize its aircraft state."""

import numpy as np

from algorithms.common.rollout.native_engine import NativeEdgeEngine
from scenes.expert_maps import load_task
from training.config import default_config
from training.rollout import MJXTrainingEnvironment


class MapData:
    def __init__(self, root, entry):
        self.task = load_task(root, entry)
        self.boxes = np.array(
            [
                [o.x_m, o.y_m, o.z_m, o.sx_m / 2, o.sy_m / 2, o.sz_m / 2]
                for o in self.task.scene.obstacles
            ]
        )
        if entry["split"] != "test":
            raise ValueError("Expected a frozen test scene")
        cfg = default_config()
        cfg["scene"]["max_obstacles"] = max(54, len(self.task.scene.obstacles))
        cfg["rollout"].update(
            command_dt=0.1, horizon=10, execution_steps=10, episode_duration_s=1.0
        )
        self.engine = NativeEdgeEngine(MJXTrainingEnvironment(cfg, task=self.task, composed=True))
        self.initial = self.engine.env._reset_one(
            self.task.start_enu, self.task.heading_rad, self.task.initial_speed
        )
