import numpy as np
from scipy import sparse

from algorithms.sfc_scp.solver import factor_direction, solve


def test_elimination_matches_full_newton_system():
    h = sparse.diags([2.0, 3.0])
    a = sparse.csr_matrix([[1.0, 2.0], [-1.0, 0.0], [0.0, -1.0]])
    slack = np.array([0.3, 0.4, 0.5])
    dual = np.array([1.0, 20.0, 3.0])
    rd, rp, rc = np.arange(2.0), np.arange(3.0), np.array([0.5, -0.1, 0.2])
    full = np.block(
        [
            [h.toarray(), a.T.toarray(), np.zeros((2, 3))],
            [a.toarray(), np.zeros((3, 3)), np.eye(3)],
            [np.zeros((3, 2)), np.diag(slack), np.diag(dual)],
        ]
    )
    actual = factor_direction(h, a, slack, dual)(rd, rp, rc)
    np.testing.assert_allclose(np.concatenate(actual), np.linalg.solve(full, -np.r_[rd, rp, rc]))


def test_constrained_minimum():
    x = solve(
        sparse.eye(1), np.array([-3.0]), sparse.csr_matrix([[1.0], [-1.0]]), np.array([2.0, 0.0])
    )
    np.testing.assert_allclose(x, [2.0], atol=1e-6)
