"""Algorithm 1 supporting planes of clearance-expanded axis-aligned buildings."""

import numpy as np
from algorithms.common.search.geometry import PLANNING_MARGIN_M as REQUIRED_CLEARANCE_M


# Clearance for the planned reference; executable traces use the benchmark margin.
TRACKING_RESERVE_M = 3.0
REFERENCE_CLEARANCE_M = REQUIRED_CLEARANCE_M


def halfspaces(seed, boxes, margin=3.0):
    centers, sizes = boxes[:, :3], boxes[:, 3:] + margin
    nearest = np.clip(seed, centers - sizes, centers + sizes)
    normals = nearest - seed
    distances = np.linalg.norm(normals, axis=1)
    if np.any(distances < 1e-9):
        raise ValueError("corridor_seed_inside_expanded_obstacle")
    normals /= distances[:, None]
    return normals, np.einsum("ij,ij->i", normals, nearest)


def segment_planes(start, end, boxes, margin=3.0):
    """Support each expanded box at the point nearest to this seed segment."""
    lo, hi = boxes[:, :3] - boxes[:, 3:] - margin, boxes[:, :3] + boxes[:, 3:] + margin
    direction = end - start
    left, right = np.zeros(len(boxes)), np.ones(len(boxes))
    for _ in range(45):
        mid = (left + right) / 2
        point = start + mid[:, None] * direction
        derivative = (point - np.clip(point, lo, hi)) @ direction
        left, right = np.where(derivative < 0, mid, left), np.where(derivative >= 0, mid, right)
    p = start + ((left + right) / 2)[:, None] * direction
    nearest = np.clip(p, lo, hi)
    vector = nearest - p
    distance = np.linalg.norm(vector, axis=1)
    if np.any(distance < 1e-7):
        raise ValueError("sas_edge_intersects_expanded_box")
    normals = vector / distance[:, None]
    return normals, np.sum(normals * nearest, axis=1) - np.minimum(1e-3, distance * 0.5)
