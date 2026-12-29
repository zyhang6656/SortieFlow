from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Literal

ObstacleKind = Literal["box", "cylinder"]


@dataclass(frozen=True)
class ObstacleSpec:
    kind: ObstacleKind
    x_m: float
    y_m: float
    z_m: float
    sx_m: float
    sy_m: float
    sz_m: float
    name: str = "obstacle"

    def validate(self, length_m: float, width_m: float, height_m: float) -> None:
        if self.kind not in ("box", "cylinder"):
            raise ValueError(f"unsupported obstacle kind: {self.kind}")
        if min(self.sx_m, self.sy_m, self.sz_m) <= 0:
            raise ValueError("obstacle dimensions must be positive")
        if not (-length_m / 2 + self.sx_m / 2 <= self.x_m <= length_m / 2 - self.sx_m / 2):
            raise ValueError(f"obstacle {self.name} exceeds map length")
        if not (-width_m / 2 + self.sy_m / 2 <= self.y_m <= width_m / 2 - self.sy_m / 2):
            raise ValueError(f"obstacle {self.name} exceeds map width")
        if not (self.sz_m / 2 <= self.z_m <= height_m - self.sz_m / 2):
            raise ValueError(f"obstacle {self.name} exceeds map height")


@dataclass(frozen=True)
class SceneSpec:
    length_m: float = 700.0
    width_m: float = 240.0
    height_m: float = 120.0
    obstacles: tuple[ObstacleSpec, ...] = ()
    seed: int = 0

    def validate(self) -> None:
        if min(self.length_m, self.width_m, self.height_m) <= 0:
            raise ValueError("map dimensions must be positive")
        for obstacle in self.obstacles:
            obstacle.validate(self.length_m, self.width_m, self.height_m)


_PRESET_CONFIG = {
    # count, minimum free gap, counts for low/medium/high buildings
    "easy": (12, 40.0, (6, 4, 2)),
    "medium": (16, 30.0, (6, 6, 4)),
    "hard": (24, 20.0, (6, 10, 8)),
    # Same hard map, retaining all original buildings, plus 12 infill buildings.
    "hard_dense": (36, 15.0, (9, 15, 12)),
}

_HEIGHT_BANDS = ((10.0, 30.0), (40.0, 70.0), (80.0, 110.0))


def _clear_of_existing(
    candidate: ObstacleSpec, obstacles: list[ObstacleSpec], gap_m: float
) -> bool:
    """Keep the requested free horizontal gap for nearby rectangular footprints."""
    for other in obstacles:
        dx = abs(candidate.x_m - other.x_m)
        dy = abs(candidate.y_m - other.y_m)
        x_limit = (candidate.sx_m + other.sx_m) / 2.0 + gap_m
        y_limit = (candidate.sy_m + other.sy_m) / 2.0 + gap_m
        if dx < x_limit and dy < y_limit:
            return False
    return True


def _mixed_obstacles(name: str, rng: random.Random) -> list[ObstacleSpec]:
    _, gap_m, band_counts = _PRESET_CONFIG[name]
    obstacles = _mixed_obstacles("hard", rng) if name == "hard_dense" else []
    if name == "hard_dense":
        band_counts = tuple(
            total - base for total, base in zip(band_counts, _PRESET_CONFIG["hard"][2])
        )
    bands = [band for band, amount in enumerate(band_counts) for _ in range(amount)]
    rng.shuffle(bands)

    for i, band in enumerate(bands):
        low, high = _HEIGHT_BANDS[band]
        for _ in range(5000):
            sx = rng.uniform(18.0, 30.0)
            sy = rng.uniform(18.0, 30.0)
            sz = rng.uniform(low, high)
            candidate = ObstacleSpec(
                "box",
                rng.uniform(-285.0, 285.0),
                rng.uniform(-92.0, 92.0),
                sz / 2.0,
                sx,
                sy,
                sz,
                f"building_{len(obstacles):02d}",
            )
            if _clear_of_existing(candidate, obstacles, gap_m):
                obstacles.append(candidate)
                break
        else:
            raise RuntimeError(f"could not place {name} obstacle {i} with gap {gap_m} m")
    return obstacles


def preset_scene(name: str, *, seed: int = 0) -> SceneSpec:
    if name not in _PRESET_CONFIG:
        raise ValueError("preset must be easy, medium, hard, or hard_dense")
    rng = random.Random(seed)
    scene = SceneSpec(obstacles=tuple(_mixed_obstacles(name, rng)), seed=seed)
    scene.validate()
    return scene
