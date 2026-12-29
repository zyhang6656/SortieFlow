import numpy as np

from algorithms.sfc_scp.corridor import halfspaces, segment_planes
from algorithms.sfc_scp.corridor import (
    REFERENCE_CLEARANCE_M,
    REQUIRED_CLEARANCE_M,
    TRACKING_RESERVE_M,
)
from algorithms.common.search.geometry import segments_clear
from algorithms.sfc_scp.dynamics import defects
from algorithms.sfc_scp.scp import linearization


def test_planes_separate_seed_edge_from_expanded_box():
    boxes = np.array([[1.0, 1.0, 5.0, 1.0, 1.0, 1.0]])
    start, end = np.array([-8.0, -7.0, 5.0]), np.array([7.0, -5.0, 5.0])
    for normals, offsets in (halfspaces(start, boxes), segment_planes(start, end, boxes)):
        assert np.all(normals @ start < offsets)
        support_min = np.sum(normals * boxes[:, :3] - abs(normals) * (boxes[:, 3:] + 3.0), axis=1)
        assert np.all(support_min >= offsets - 1e-10)
    assert np.all(normals @ end < offsets)


def test_trapezoidal_jacobian_includes_time_and_loads():
    rng = np.random.default_rng(42)
    nodes = rng.normal(0, 0.2, (4, 9))
    nodes[:, 3] += 15.0
    step = rng.normal(size=nodes.size + 1)
    perturb = step[:-1].reshape(nodes.shape)
    dt, epsilon = 0.8, 1e-5
    centered = (
        defects(nodes + epsilon * perturb, dt + epsilon * step[-1])
        - defects(nodes - epsilon * perturb, dt - epsilon * step[-1])
    ) / (2 * epsilon)
    np.testing.assert_allclose(linearization(nodes, dt) @ step, centered.ravel(), atol=1e-8)


def test_level_trim_has_zero_defect():
    nodes = np.array(
        [
            [0.0, 0.0, 30.0, 15.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [15.0, 0.0, 30.0, 15.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(defects(nodes, 1.0), 0.0)


def test_reference_reserve_keeps_a_displaced_segment_outside_the_replay_box():
    boxes = np.array([[0.0, 0.0, 10.0, 2.0, 2.0, 5.0]])
    obstacles = dict(centers=boxes[:, :3], half_sizes=boxes[:, 3:], mask=[True])
    assert REFERENCE_CLEARANCE_M == REQUIRED_CLEARANCE_M == 3.0
    for margin, expected_safe in [
        (REQUIRED_CLEARANCE_M, False),
        (REFERENCE_CLEARANCE_M + TRACKING_RESERVE_M, True),
    ]:
        edge = np.array([[-9.0, 2.0 + margin + 0.01, 10.0], [9.0, 2.0 + margin + 0.01, 10.0]])
        a, b = segment_planes(*edge, boxes, margin)
        assert np.all(edge @ a.T <= b)
        assert (
            segments_clear(edge - [0.0, 0.25, 0.0], obstacles, [100.0, 100.0, 60.0], 3.0)
            == expected_safe
        )


def test_soft_reserve_in_a_narrow_passage():
    from scipy import sparse
    from algorithms.sfc_scp.scp import clearance_cost, soft_clearance_rows
    from algorithms.sfc_scp.solver import solve

    # Remaining corridor after hard 3 m expansion: x in [0, 1].
    normals = sparse.csr_matrix([[-1.0], [1.0]])
    limits = np.array([0.0, 1.0])
    geometry, slack = soft_clearance_rows(normals, [0, 0], 1)
    a = sparse.bmat([[normals, sparse.csr_matrix((2, 1))], [geometry, slack]])
    margin = REQUIRED_CLEARANCE_M
    cost = clearance_cost(0.0, margin)
    x, loss = solve(
        sparse.diags([1e-8, cost / margin**2]),
        np.array([0.0, cost / margin]),
        a,
        np.r_[limits, limits],
    )
    np.testing.assert_allclose([x, loss], [0.5, -0.5], atol=1e-5)
    assert np.all(np.diff(clearance_cost(np.array([0.0, 1.0, 2.0, 3.0, 6.0]), margin)) < 0.0)
