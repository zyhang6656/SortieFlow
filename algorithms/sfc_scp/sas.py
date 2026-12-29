"""Round-trip composition of the repository's CJA Section 3.1 search."""

import numpy as np

from algorithms.common.search.sas import SASSettings, search
from .corridor import REFERENCE_CLEARANCE_M


def roundtrip(home, goal, heading, obstacles, bounds, *, margin=REFERENCE_CLEARANCE_M):
    settings = SASSettings(
        climb_max_rad=np.deg2rad(5.0), max_length_m=3000.0, goal_radius_m=1e-8, margin_m=margin
    )
    if np.linalg.norm(np.subtract(home, goal)) <= settings.goal_radius_m:
        raise ValueError("sas_coincident_gates")
    parts = []
    for start, end in ((home, goal), (goal, home)):
        result = search(start, end, obstacles, bounds, initial_heading=heading, settings=settings)
        if result["status"] != "complete":
            raise ValueError("sas_" + result["reason"])
        path = result["path"]
        if np.linalg.norm(path[-1] - end) > settings.goal_radius_m:
            raise ValueError("sas_missing_exact_gate")
        delta = path[-1] - path[-2]
        heading = np.arctan2(delta[1], delta[0])
        parts.append(path)
    return parts
