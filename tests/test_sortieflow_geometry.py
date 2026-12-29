"""Analytic examples and seeded independent checks against dense 3-D sampling."""

import math
import numpy as np
import pytest
from algorithms.sortieflow.obstacle import contact, offset, arc, ObstacleEstimate


def test_straight_and_altitude():
    box = (10.0, 20.0, -2.0, 1.0, -1.0, 1.0)
    assert contact(1.0, 0.0, 0.0, 0.0, 40.0, box) == 10.0
    assert contact(1.0, 0.0, 0.0, 0.2, 40.0, box) == 40.0
    assert contact(1.0, 0.0, 0.0, 0.1, 40.0, (10.0, 20.0, -2.0, 1.0, 1.5, 1.8)) == 15.0
    assert contact(1.0, 0.0, 0.0, -0.1, 40.0, (10.0, 20.0, -2.0, 1.0, -1.8, -1.5)) == 15.0
    assert contact(1.0, 0.0, 0.0, 0.0, 40.0, (-2.0, 20.0, -2.0, 1.0, -1.0, 1.0)) == 0.0
    assert contact(0.0, -1.0, 0.0, 0.0, 40.0, (-1.0, 1.0, -10.0, -6.0, -1.0, 1.0)) == 6.0


def test_arc_both_signs_and_tangent():
    for side in (-1, 1):
        k = side / 20.0
        b = (10.0, 12.0, -20.0, 20.0, -1.0, 1.0)
        assert contact(1.0, 0.0, k, 0.0, 34.0, b) == pytest.approx(20.0 * math.pi / 6)
        assert contact(
            1.0, 0.0, k, 0.0, 34.0, (20.0, 24.0, -30.0, 30.0, -1.0, 1.0)
        ) == pytest.approx(10.0 * math.pi, abs=1e-6)
        assert contact(1.0, 0.0, k, 0.0, 34.0, (1.0, 2.0, -1.0, 1.0, 7.0, 8.0)) == 34.0
        assert contact(1.0, 0.0, k, 0.0, 34.0, (8.0, 12.0, -1.0, 1.0, -1.0, 1.0)) == 34.0


def test_guides_and_caps():
    for angle in np.deg2rad([-36, -12, 0, 12, 36]):
        x, y = 40 * math.cos(angle), 40 * math.sin(angle)
        k, m, l = arc(1.0, 0.0, x, y, 1.0, 16.0, 1 / 17)
        np.testing.assert_allclose([*offset(1.0, 0.0, k, l), m * l], [x, y, 1.0], atol=1e-12)
        assert abs(k * l - 2 * angle) < 1.0e-12
    k, m, l = arc(1.0, 0.0, 10.0, 10.0, -10.0, 15.0, 1 / 17)
    assert k == 1 / 17 and m == pytest.approx(math.tan(math.radians(-5)))
    assert arc(1.0, 0.0, 40.0, 0.0, 0.0, 10.0, 1 / 17)[2] == 30.0


def test_overlapping_and_multiple_boxes():
    gen = lambda x, g: np.tile([40.0, 0.0, 50.0], (16, 1))
    x = np.array([0.0, 0.0, 50.0, 15.0, 0.0, 0.0, 0.0, 0.0])
    g = np.array([120.0, 0.0, 50.0])
    a, b = [14.0, 0.0, 50.0, 1.0, 1.0, 1.0], [28.0, 0.0, 50.0, 1.0, 1.0, 1.0]
    for boxes, expected in (([], 0.0), ([a, b], 30.0), ([b, a, a], 30.0), ([b], 16.0)):
        model = ObstacleEstimate(np.asarray(boxes), gen, 9.8066)
        assert model(x, True, -g, g, 24.0) == pytest.approx(120.0 + expected)


def test_random_contacts():
    rng = np.random.default_rng(42)
    hit = 0
    for _ in range(500):
        heading = rng.uniform(-math.pi, math.pi)
        c, s = math.cos(heading), math.sin(heading)
        slope = rng.uniform(-0.087, 0.466)
        k = rng.uniform(-1 / 17, 1 / 17)
        l = rng.uniform(10, 48)
        t = rng.uniform(0, l)
        centre = np.array([*offset(c, s, k, t), slope * t]) + rng.uniform(-4.0, 4.0, 3)
        half = rng.uniform(0.5, 6.0, 3)
        low, high = centre - half, centre + half
        d = contact(c, s, k, slope, l, np.column_stack([low, high]).ravel())
        assert 0 <= d <= l
        if d < l:
            hit += 1
            pt = [*offset(c, s, k, d), d * slope]
            assert np.all(pt >= low - 1e-8) and np.all(pt <= high + 1e-8)
        z = np.linspace(0, l, 8193)
        px = (np.sin(heading + k * z) - s) / k
        py = (c - np.cos(heading + k * z)) / k
        path = np.stack([px, py, slope * z], axis=1)
        idx = np.flatnonzero(((path >= low) & (path <= high)).all(axis=1))
        if idx.size:
            assert 0 <= z[idx[0]] - d + 1.0e-8 <= l / 8192 + 2.0e-8
    assert hit > 200
