"""Three-degree-of-freedom point-mass model in ENU coordinates."""

import numpy as np


def rates(nodes):
    v, yaw, gamma, nx, ny, nz = nodes[:, 3:].T
    cg, sg = np.cos(gamma), np.sin(gamma)
    return np.column_stack(
        (
            v * cg * np.cos(yaw),
            v * cg * np.sin(yaw),
            v * sg,
            9.80665 * (nx - sg),
            9.80665 * ny / (v * cg),
            9.80665 * (nz - cg) / v,
        )
    )


def defects(nodes, dt):
    f = rates(nodes)
    return np.diff(nodes[:, :6], axis=0) - 0.5 * dt * (f[:-1] + f[1:])
