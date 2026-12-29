"""Closed-loop lookahead tracking of a planned round trip."""

import numpy as np
from algorithms.common.constraints.task_gate import DIM

from .waypoint_bank import waypoint_bank_rad

JITEP_LOOKAHEAD_M = 25.0


def waypoint_command(
    start, point, location, velocity, speed, limit, lookahead=JITEP_LOOKAHEAD_M, *, xp=np, dim=DIM
):
    """Compute one SAS*+JITEP segment command for NumPy or JAX arrays (..., 3) in ENU.

    Keep start fixed until capture. Pass lookahead=None to aim directly at
    point. Physical output is [bank rad, flight path angle rad, 15 m/s].
    The second output is normalized for the project's fixed-wing controller.
    Use dim=2 for level flight or dim=3 for altitude guidance.
    """
    delta = point - location
    if lookahead is not None:
        segment = point - start
        length = xp.linalg.norm(segment, axis=-1)
        direction = segment / xp.maximum(length[..., None], 1e-9)
        progress = xp.clip(xp.sum((location - start) * direction, axis=-1), 0.0, length)
        delta = delta - xp.maximum(length - progress - lookahead, 0.0)[..., None] * direction
    heading = xp.arctan2(velocity[..., 1], velocity[..., 0])
    bank = waypoint_bank_rad(delta, speed, heading, limit, xp=xp)
    gamma = xp.zeros_like(bank)
    if dim == 3:
        gamma = xp.clip(
            xp.arctan2(delta[..., 2], lookahead or JITEP_LOOKAHEAD_M),
            xp.deg2rad(-5.0),
            xp.deg2rad(25.0),
        )
    physical = xp.stack((bank, gamma, xp.full_like(bank, 15.0)), axis=-1)
    normalized = xp.stack(
        (bank / limit, gamma / xp.deg2rad(xp.where(gamma >= 0, 25.0, 5.0)), xp.zeros_like(bank)),
        axis=-1,
    )
    return physical, normalized
