"""State-space coordinates and linear conditional flow. Physical time spans 3 s."""

import torch


def coordinates(path, start):
    """Local ENU with a straight cruise reference; no future observation in the origin."""
    h = start[:, None, 4]
    c, s = h.cos(), h.sin()
    dx, dy, dz = (path[:, :, :3] - start[:, None, :3]).unbind(-1)
    course = path[:, :, 4] - h
    cruise = torch.arange(1, 31, device=path.device, dtype=path.dtype) * 1.5
    return torch.stack(
        (
            (dx * c + dy * s - cruise) / 3,
            (-dx * s + dy * c) / 8,
            dz / 2,
            (path[:, :, 3] - 15) / 2,
            torch.atan2(course.sin(), course.cos()) / 0.6,
            path[:, :, 5] / 0.1,
            path[:, :, 6] / 0.5,
            path[:, :, 7],
        ),
        -1,
    )


def interpolate(noise, target, t):
    return torch.lerp(noise, target, t[:, None, None])


def velocity(x, endpoint, t):
    # Left endpoints only. The ODE is never evaluated at t=1.
    return (endpoint - x) / (1 - t[:, None, None])
