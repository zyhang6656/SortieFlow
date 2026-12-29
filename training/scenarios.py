"""ENU task geometry and fixed-width network conditions."""

from dataclasses import dataclass
import numpy as np
from scenes.scene_spec import SceneSpec


@dataclass(frozen=True)
class TrainingTask:
    scene: SceneSpec
    start_enu: tuple[float, float, float]
    goal_enu: tuple[float, float, float]
    initial_speed: float = 15.0
    heading_rad: float = 0.0
    split: str = "train"
    seed: int = 7
    gamma_enabled: bool = True

    def validate(self):
        self.scene.validate()
        if (
            not np.isfinite(
                [*self.start_enu, *self.goal_enu, self.initial_speed, self.heading_rad]
            ).all()
            or self.initial_speed <= 0
        ):
            raise ValueError("task state must be finite with positive speed")
        for point in (self.start_enu, self.goal_enu):
            x, y, z = point
            if not (
                -self.scene.length_m / 2 <= x <= self.scene.length_m / 2
                and -self.scene.width_m / 2 <= y <= self.scene.width_m / 2
                and 0 < z < self.scene.height_m
            ):
                raise ValueError("task endpoint outside map or on ground/ceiling")
            for o in self.scene.obstacles:
                if o.kind != "box":
                    raise ValueError("training supports only box obstacles")
                delta = np.abs(np.asarray(point) - [o.x_m, o.y_m, o.z_m]) - [
                    o.sx_m / 2,
                    o.sy_m / 2,
                    o.sz_m / 2,
                ]
                if np.linalg.norm(np.maximum(delta, 0)) <= 1.6:
                    raise ValueError("task endpoint lacks obstacle clearance")


def trim_task():
    return TrainingTask(
        SceneSpec(obstacles=(), seed=21),
        (-30.0, 0.0, 30.0),
        (30.0, 0.0, 30.0),
        split="train",
        seed=21,
        gamma_enabled=True,
    )


def obstacle_arrays(task, max_obstacles=24, *, canonical=True):
    task.validate()
    if (
        isinstance(max_obstacles, bool)
        or not isinstance(max_obstacles, int)
        or max_obstacles <= 0
        or len(task.scene.obstacles) > max_obstacles
    ):
        raise ValueError("invalid obstacle capacity")
    centers = np.zeros((max_obstacles, 3), np.float32)
    half_sizes = np.zeros_like(centers)
    mask = np.zeros(max_obstacles, np.float32)
    obstacles = task.scene.obstacles
    if canonical:
        obstacles = sorted(obstacles, key=lambda o: (o.x_m, o.y_m, o.z_m, o.sx_m, o.sy_m, o.sz_m))
    for i, o in enumerate(obstacles):
        centers[i] = [o.x_m, o.y_m, o.z_m]
        half_sizes[i] = np.asarray([o.sx_m, o.sy_m, o.sz_m]) / 2
        mask[i] = 1
    return dict(centers=centers, half_sizes=half_sizes, mask=mask)
