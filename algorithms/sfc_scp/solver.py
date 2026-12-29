"""Infeasible-start predictor–corrector IPM for min .5 x'Hx + g'x, Ax <= b."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def factor_direction(hessian, a, slack, dual):
    """Eliminate inequality slack and multiplier increments; reuse LU in the corrector."""
    ratio = dual / slack
    # Keep nearly active multipliers in the reduced system. Forming their
    # normal equations would amplify roundoff as the corresponding slacks vanish.
    retained = ratio > 10.0
    small, active = a[~retained], a[retained]
    system = hessian + small.T @ sparse.diags(ratio[~retained]) @ small
    if retained.any():
        system = sparse.bmat([[system, active.T], [active, -sparse.diags(1 / ratio[retained])]])
    lu = splu(system.tocsc())

    def direction(rd, rp, rc):
        rhs = -rd + small.T @ (rc[~retained] / slack[~retained] - ratio[~retained] * rp[~retained])
        solution = lu.solve(np.r_[rhs, rc[retained] / dual[retained] - rp[retained]])
        dx = solution[: len(rd)]
        ds = -rp - a @ dx
        dy = np.empty_like(dual)
        dy[~retained] = (-rc[~retained] - dual[~retained] * ds[~retained]) / slack[~retained]
        dy[retained] = solution[len(rd) :]
        return dx, dy, ds

    return direction


def step_length(value, delta, fraction):
    falling = delta < 0
    return min(1.0, fraction * np.min(-value[falling] / delta[falling], initial=np.inf))


def solve(hessian, g, a, b, tolerance=1e-7, iterations=100):
    a = sparse.csr_matrix(a)
    x = np.zeros(len(g))
    slack = np.maximum(1.0, b)
    dual = np.ones(len(b))
    for _ in range(iterations):
        rd = hessian @ x + g + a.T @ dual
        rp = a @ x + slack - b
        mu = np.mean(slack * dual)
        if max(np.max(abs(rd)) / (1 + np.max(abs(g))), np.max(abs(rp)), mu) < tolerance:
            return x
        direction = factor_direction(hessian, a, slack, dual)
        product = slack * dual
        _, dy, ds = direction(rd, rp, product)
        affine = (slack + step_length(slack, ds, 1.0) * ds) @ (
            dual + step_length(dual, dy, 1.0) * dy
        )
        sigma = np.clip(affine / (len(b) * mu), 0.0, 1.0) ** 3
        dx, dy, ds = direction(rd, rp, product + dy * ds - sigma * mu)
        primal_step = step_length(slack, ds, 0.995)
        dual += step_length(dual, dy, 0.995) * dy
        x += primal_step * dx
        slack += primal_step * ds
    raise RuntimeError("ipm_iteration_limit")
