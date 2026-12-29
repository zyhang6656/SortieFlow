import numpy as np


def waypoint_bank_rad(delta, speed, heading, limit, xp=np):
    """Point tracking law shared by the native and 100 ms JITEP rollouts."""
    error = xp.arctan2(delta[..., 1], delta[..., 0]) - heading
    bank = -xp.arctan2(
        2 * speed**2 * xp.sin(error),
        9.80665 * xp.maximum(xp.linalg.norm(delta[..., :2], axis=-1), 1.0),
    )
    return xp.clip(bank, -limit, limit)
