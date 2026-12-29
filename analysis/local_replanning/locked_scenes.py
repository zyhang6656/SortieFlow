"""Obstacle layouts and motion schedules for experiments 5 and 6."""

import hashlib
import json
from pathlib import Path

import numpy as np
from .scenarios import World as Geometry, START, GOAL, SEEDS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "timed_results"
MAP_FILE = ROOT / "fixed_scenes" / "locked_56.json"
MAP_SHA256 = "f03e5fa2ea0366d6c3eb1f3bd5c72be542804fe0b55293267e6bff79dca89144"
WEIGHT_SHA256 = "46423d6fe6c558cd113dbcfed5ff8a2fcd2129908cfd82719cb2cd1fe291a5bf"
RANKING_SHA256 = "0c5979793755938d468b23345a619218a517b309e6b002e7944e8e8a408874c9"


class OriginalWorld(Geometry):
    def __init__(self, kind):
        raw = MAP_FILE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != MAP_SHA256:
            raise ValueError("Locked obstacle layout changed")
        data = json.loads(raw)
        if not (
            np.array_equal(data["start"], START)
            and np.array_equal(data["goal"], GOAL)
            and np.array_equal(data["return_to"], START)
        ):
            raise ValueError("Mission endpoints changed")
        desc = data[kind]
        self.kind, self.seed = kind, desc["seed"]
        if self.seed != SEEDS[kind]:
            raise ValueError("Map ID changed")
        for key in ("base", "omega", "amplitude", "phase"):
            arr = np.array(desc[key], dtype=float)
            arr.setflags(write=False)
            setattr(self, key, arr)
        self.dynamic = np.arange(len(self.base)) >= 54
        self.dynamic.setflags(write=False)


MOTION_FILE = ROOT / "fixed_scenes" / "locked_motion_56.json"
MOTION_SHA256 = "91ee22f392979af576f0df2ac7c1d68e1dd80ca9159ec0933166f771626c3c6c"


class World(OriginalWorld):
    """Use the exact original t=0 boxes. The timing file changes only the period."""

    def __init__(self, kind):
        super().__init__(kind)
        if kind == "static":
            return
        raw = MOTION_FILE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != MOTION_SHA256:
            raise ValueError("Locked motion schedule changed")
        config = json.loads(raw)
        if config["layout_sha256"] != MAP_SHA256:
            raise ValueError("Layout and schedule mismatch")
        start = self.at(0.0)
        self.omega = 2 * np.pi / np.asarray(config["period_s"])
        self.omega.setflags(write=False)
        np.testing.assert_array_equal(self.at(0.0), start)
