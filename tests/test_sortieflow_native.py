"""Differential tests for the compiled 16-direction score and incremental search."""

import os
from analysis.local_replanning import environment as settings
from algorithms.sortieflow import obstacle as g
from algorithms.sortieflow import planner as gl
from dynamics.reference import GRAVITY
from pathlib import Path
import pytest
import numpy as np


def check(boxes, states, phases, goal, home):
    from algorithms.sortieflow.replanning.native.kernel import Compiled

    model = Compiled(boxes, goal, home)
    ref = g.ObstacleEstimate(boxes, gl.three_range_guides, -GRAVITY[2])
    expected = np.array([ref(x, r, goal, home, 24.0) for x, r in zip(states, phases)])
    out, points = model.inspect(states, phases)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1.0e-9)
    for i, (x, r) in enumerate(zip(states, phases)):
        np.testing.assert_allclose(
            points[i], gl.three_range_guides(x, home if r else goal), rtol=0, atol=2.0e-12
        )
    return out


def test_bounds_and_multiple_obstacles():
    rng = np.random.default_rng(51007)
    states = rng.uniform(
        [-60, -60, 12, 10, -np.pi, -0.087, -0.85, -0.1],
        [60, 60, 100, 20, np.pi, 0.43, 0.85, 0.1],
        size=(512, 8),
    )
    phases = rng.random(len(states)) < 0.5
    boxes = rng.uniform([-65, -65, 10, 1, 1, 3], [65, 65, 50, 12, 14, 50], size=(51, 6))
    for b in [np.empty((0, 6)), boxes, boxes[::-1]]:
        check(b, states, phases, np.array([25.0, 0.0, 50.0]), np.array([-75.0, 0.0, 50.0]))


def test_straight_and_gate_boundary():
    x = np.array([[0.0, 0.0, 50.0, v, 0.0, 0.0, 0.0, 0.0] for v in (10.0, 15.0, 20.0)])
    home = np.array([-200.0, 0.0, 50.0])
    for dx in [2.0, 2.000001, 15.0, 45.0, 45.000001]:
        check(
            np.array([[15.0, 5.0, 50.0, 3.0, 2.0, 5.0], [31.0, 0.0, 50.0, 2.0, 2.0, 5.0]]),
            x,
            np.zeros(len(x), bool),
            np.array([dx, 0.0, 50.0]),
            home,
        )
