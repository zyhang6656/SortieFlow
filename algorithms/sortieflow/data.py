"""FM conditioning and rotation augmentation."""
import numpy as np

NEIGHBORS = 4


SENSING_RADIUS_M = 60.


def half_turn_condition(condition_rows):
    """Express the same scene in horizontal axes rotated by half a turn."""
    rotated = np.array(condition_rows, copy=True)
    rotated[..., [0, 1, 3, 4, 7, 8]] *= -1
    rotated[..., 13::7] *= -1
    rotated[..., 14::7] *= -1
    return rotated


def radius_condition(x, point, phase, boxes):
    return condition(x, point, phase, boxes, radius_m=SENSING_RADIUS_M)


def condition(x, point, phase, boxes, *, radius_m=None):
    relative = np.asarray(point) - x[:3]
    slots = NEIGHBORS if radius_m is None else max(1, len(boxes))
    local = np.zeros((slots, 7))
    if len(boxes):
        delta = boxes[:, :3] - x[:3]
        gap = np.maximum(np.abs(delta) - boxes[:, 3:], 0.)
        distance = np.linalg.norm(gap, axis=1)
        ids = np.argsort(distance, kind="stable")
        ids = ids[:NEIGHBORS] if radius_m is None else ids[distance[ids] <= radius_m]
        local[:len(ids), :3] = delta[ids] / 50
        local[:len(ids), 3:6] = boxes[ids, 3:] / 50
        local[:len(ids), 6] = 1
    return np.asarray([*(relative / 30), *(x[:3] / 500), x[3] / 15,
                       np.sin(x[4]), np.cos(x[4]), *x[5:], phase, *local.ravel()], np.float32)


