"""Compute point-mass dynamics and integration residuals."""

import numpy as np
from scipy.integrate import solve_ivp


COMPONENTS = ["east_m_s", "north_m_s", "up_m_s", "speed_m_s2", "yaw_rad_s", "gamma_rad_s"]


def solve_leg(times, start, rhs):
    result = [start]
    for left, right in zip(times[:-1], times[1:]):
        sol = solve_ivp(
            lambda t, x: rhs(t, x, left, right),
            (left, right),
            result[-1],
            method="DOP853",
            rtol=2e-12,
            atol=2e-13,
            t_eval=[right],
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        result.append(sol.y[:, -1])
    return np.asarray(result)


def coordinated_rates(state, bank, thrust, lift, ac):
    v, yaw, gamma = state[:, 3:].T
    cg, sg = np.cos(gamma), np.sin(gamma)
    drag = ac.drag_parasite * v**2 + ac.drag_induced * (lift / v) ** 2
    return np.column_stack(
        (
            v * cg * np.cos(yaw),
            v * cg * np.sin(yaw),
            v * sg,
            (thrust - drag) / ac.mass - ac.gravity * sg,
            -lift * np.sin(bank) / (ac.mass * v * cg),
            (lift * np.cos(bank) / ac.mass - ac.gravity * cg) / v,
        )
    )
