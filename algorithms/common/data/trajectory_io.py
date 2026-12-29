"""Serialization of search and replay artifacts."""

from pathlib import Path
import hashlib
import json
import numpy as np


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def save_result(out, stem, result):
    r = dict(result)
    arrays = {}
    for name in ("trajectory", "replay"):
        for key, value in r.pop(name, {}).items():
            arrays[name + "_" + key] = value
    for key in (
        "path",
        "controls",
        "waypoints_enu",
        "waypoint_split",
        "lookahead_m",
        "max_segment_commands",
    ):
        if key in r:
            arrays[key] = r.pop(key)
    if arrays:
        path = out / (stem + ".npz")
        np.savez_compressed(path, **arrays)
        r["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(out / (stem + ".json"), r)
    return r
