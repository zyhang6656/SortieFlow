"""Trapezoidal SCP with node corridors, variable time step and L1 elastic dynamics."""

import numpy as np
from scipy import sparse

from .corridor import REFERENCE_CLEARANCE_M, halfspaces, segment_planes
from .dynamics import defects, rates
from .solver import solve


CLEARANCE_WEIGHT = 9.0
SEED_POSITION_WEIGHT = 0.005


def soft_clearance_rows(corridor, owners, node_count):
    """Assign each plane to the knot's maximum loss of clearance."""
    rows = np.arange(len(owners))
    slack = sparse.csr_matrix((-np.ones(len(rows)), (rows, owners)), shape=(len(rows), node_count))
    return corridor, slack


def clearance_cost(gap, margin):
    """Smooth cost of proximity to the hard corridor, scaled by its margin."""
    return CLEARANCE_WEIGHT * np.exp(-gap / margin)


def merit(nodes, dt, planes, seed_positions, margin):
    gaps = np.array([np.min(b - a @ p) for p, (a, b) in zip(nodes[:, :3], planes)])
    return (
        np.sum(nodes[:, 6:] ** 2)
        + (len(nodes) - 1) * dt
        + clearance_cost(gaps, margin).sum()
        + 0.5 * SEED_POSITION_WEIGHT * np.sum((nodes[:, :3] - seed_positions) ** 2)
        + 1e3 * np.sum(abs(defects(nodes, dt)))
    )


def initial_guess(parts, speed, heading):
    paths = []
    for path in parts:
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        # Keep each SAS vertex. Split long edges to resolve turns at the command scale.
        samples = np.unique(
            np.concatenate(
                [
                    np.linspace(a, b, max(2, int(np.ceil((b - a) / 12)) + 1))
                    for a, b in zip(distance[:-1], distance[1:])
                ]
            )
        )
        paths.append(np.column_stack([np.interp(samples, distance, axis) for axis in path.T]))
    gate = len(paths[0]) - 1
    p = np.vstack((paths[0], paths[1][1:]))
    tangent = np.gradient(p, axis=0)
    yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    gamma = np.arctan2(tangent[:, 2], np.linalg.norm(tangent[:, :2], axis=1))
    yaw[0], gamma[0] = heading, 0.0
    nodes = np.zeros((len(p), 9))
    nodes[:, :3], nodes[:, 3], nodes[:, 4], nodes[:, 5], nodes[:, 8] = p, speed, yaw, gamma, 1.0
    return nodes, np.mean(np.linalg.norm(np.diff(p, axis=0), axis=1)) / speed, gate


def linearization(nodes, dt):
    n = len(nodes)
    jac = np.zeros((n, 6, 9))
    for i in range(3, 9):
        delta = nodes.astype(complex)
        delta[:, i] += 1e-20j
        jac[:, :, i] = rates(delta).imag / 1e-20
    eye = np.eye(6, 9)
    left = sparse.block_diag(-eye - 0.5 * dt * jac[:-1], format="csr")
    right = sparse.block_diag(eye - 0.5 * dt * jac[1:], format="csr")
    blank = sparse.csr_matrix((6 * (n - 1), 9))
    f = rates(nodes)
    return sparse.hstack(
        (
            sparse.hstack((left, blank)) + sparse.hstack((blank, right)),
            -0.5 * (f[:-1] + f[1:]).reshape(-1, 1),
        ),
        format="csr",
    )


def optimize(parts, boxes, bounds, speed, heading, *, margin=REFERENCE_CLEARANCE_M):
    nodes, dt, gate = initial_guess(parts, speed, heading)
    seed_positions = nodes[:, :3].copy()
    n = len(nodes)
    planes = [halfspaces(p, boxes, margin) for p in nodes[:, :3]]
    for i in range(n - 1):
        normals, offsets = segment_planes(nodes[i, :3], nodes[i + 1, :3], boxes, margin)
        for j in (i, i + 1):
            a, b = planes[j]
            planes[j] = np.vstack((a, normals)), np.r_[b, offsets]
    lower = np.array(
        [
            -bounds[0] / 2 + margin,
            -bounds[1] / 2 + margin,
            margin,
            10.0,
            -np.inf,
            np.deg2rad(-5.0),
            -0.2,
            -1.19,
            0.8,
        ]
    )
    upper = np.array(
        [
            bounds[0] / 2 - margin,
            bounds[1] / 2 - margin,
            bounds[2] - margin,
            20.0,
            np.inf,
            np.deg2rad(25.0),
            0.2,
            1.19,
            1.2,
        ]
    )
    scene_normals = np.vstack((np.eye(3), -np.eye(3)))
    scene_offsets = np.r_[upper[:3], -lower[:3]]
    planes = [(np.vstack((a, scene_normals)), np.r_[b, scene_offsets]) for a, b in planes]
    trust = np.array([8.0, 8.0, 4.0, 1.5, 0.25, 0.08, 0.2, 0.5, 0.2])
    fixed = np.zeros_like(nodes, dtype=bool)
    fixed[0, :6] = True
    fixed[[gate, -1], :3] = True
    free = np.r_[~fixed.ravel(), True]
    h = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0], n)
    for iteration in range(60):
        lower_step = np.maximum(lower - nodes, -trust)
        upper_step = np.minimum(upper - nodes, trust)
        lo = np.r_[lower_step.ravel(), max(0.1 - dt, -0.12)][free]
        hi = np.r_[upper_step.ravel(), min(2.0 - dt, 0.12)][free]
        identity = sparse.eye(sum(free), format="csr")
        blocks, limits, owners = [], [], []
        nearest_gap = np.empty(n)
        for i, (p, (a, b)) in enumerate(zip(nodes[:, :3], planes)):
            gap = b - a @ p
            nearest_gap[i] = gap.min()
            reach = abs(a) @ trust[:3]
            # A plane farther than the nearest possible competitor throughout
            # the trust region cannot determine clearance or violate the bound.
            active = gap - reach <= max(0.0, np.min(gap + reach)) + 1e-8
            blocks.append(np.pad(a[active], ((0, 0), (0, 6))))
            limits.extend(gap[active])
            owners.extend([i] * int(active.sum()))
        corridor = sparse.block_diag(blocks, format="csr")
        corridor = sparse.hstack((corridor, sparse.csr_matrix((len(limits), 1))), format="csr")[
            :, free
        ]
        hard = sparse.vstack((identity, -identity, corridor))
        jac = linearization(nodes, dt)[:, free]
        residual = defects(nodes, dt).ravel()
        elastic = sparse.eye(len(residual))
        a = sparse.vstack(
            (
                sparse.hstack((hard, sparse.csr_matrix((hard.shape[0], len(residual))))),
                sparse.hstack((jac, -elastic)),
                sparse.hstack((-jac, -elastic)),
            )
        )
        b = np.r_[hi, -lo, limits, -residual, residual]
        # The two signed inequalities imply nonnegative elastic variables.
        hdiag = np.r_[np.r_[h, 0.0][free] + 1e-5, np.full(len(residual), 1e-7)]
        gradient = np.r_[np.r_[h * nodes.ravel(), n - 1][free], np.full(len(residual), 1e3)]
        geometry, slack = soft_clearance_rows(corridor, owners, n)
        a = sparse.bmat(
            [
                [a, sparse.csr_matrix((a.shape[0], n))],
                [sparse.hstack((geometry, sparse.csr_matrix((len(owners), len(residual))))), slack],
            ],
            format="csr",
        )
        b = np.r_[b, np.asarray(limits) - nearest_gap[owners]]
        # Taylor model in loss of clearance relative to the current knot.
        cost = clearance_cost(nearest_gap, margin)
        hdiag = np.r_[hdiag, cost / margin**2]
        gradient = np.r_[gradient, cost / margin]
        # Weakly anchor position to the SAS seed to condition the position
        # directions in the QP when several routes have similar clearance.
        position_weights = np.tile([SEED_POSITION_WEIGHT] * 3 + [0.0] * 6, n)
        displacement = np.zeros_like(nodes)
        displacement[:, :3] = nodes[:, :3] - seed_positions
        gradient[: len(lo)] += np.r_[position_weights * displacement.ravel(), 0.0][free]
        hdiag[: len(lo)] += np.r_[position_weights, 0.0][free]
        step = solve(sparse.diags(hdiag), gradient, a, b, tolerance=2e-7)
        change = np.zeros(len(free))
        change[free] = step[: len(lo)]
        delta = change[:-1].reshape(n, 9)
        fraction = 1.0
        # The first QP restores the seed to its state/control bounds. Later
        # convex combinations preserve these bounds and the fixed halfspaces.
        if iteration:
            current_cost = merit(nodes, dt, planes, seed_positions, margin)
            while (
                fraction > 1 / 128
                and merit(
                    nodes + fraction * delta,
                    dt + fraction * change[-1],
                    planes,
                    seed_positions,
                    margin,
                )
                > current_cost
            ):
                fraction *= 0.5
        nodes += fraction * delta
        dt += fraction * change[-1]
        if np.max(abs(change)) < 0.02 and np.max(abs(defects(nodes, dt))) < 1e-4:
            return dict(nodes=nodes, time=np.arange(n) * dt, gate=gate, iterations=iteration + 1)
    raise ValueError("scp_convergence_limit")
