"""Incremental search tests for experiment 6."""

import os
from analysis.local_replanning import environment as settings
import numpy as np
import pytest
from algorithms.common.search.roundtrip import Node
from algorithms.sortieflow import obstacle as geometry


def node(x, y=0.0, parent=None):
    f = np.array([x, y, 50.0, 15.0, 0.0, 0.0, 0.0, 0.0])
    return Node(None, f, parent, [], False, 0.0 if parent is None else parent.cost + 20.0)


def box(x, y):
    return np.array([[x, y, 50.0, 2.0, 2.0, 5.0]])


def tree():
    from algorithms.sortieflow.replanning.incremental import Tree

    return Tree(
        node(0.0),
        np.empty((0, 6)),
        box(10.0, 50.0),
        np.array([200.0, 0.0, 50.0]),
        np.array([0.0, 0.0, 50.0]),
    )


def attach(t, n, direction):
    xyz = np.linspace(n.parent.feature[:3], n.feature[:3], 26)
    t.add(n, direction, xyz)


def test_moved_obstacle_disconnects_descendants_and_reopens_parent():
    t = tree()
    a = node(20.0, parent=t.root)
    b = node(40.0, parent=a)
    side = node(0.0, 20.0, t.root)
    t.take()
    attach(t, a, 0)
    attach(t, b, 2)
    attach(t, side, 1)
    t.update(box(10.0, 0.0))
    assert a not in t.nodes and b not in t.nodes and side in t.nodes
    assert 0 in t.nodes[t.root].remaining and 1 not in t.nodes[t.root].remaining
    assert t.key(a) not in t.best and t.key(b) not in t.best
    assert all(n in t.nodes for _, _, n in t.opened)


def test_dynamic_blocked_direction_becomes_eligible_when_clear():
    t = tree()
    t.take()
    t.update(box(10.0, 0.0))
    t.watch(t.root, 0, np.linspace([0.0, 0.0, 50.0], [20.0, 0.0, 50.0], 26))
    assert 0 not in t.nodes[t.root].remaining
    t.update(box(10.0, 50.0))
    assert 0 in t.nodes[t.root].remaining


def test_ordered_priority_matches_current_16_point_score():
    t = tree()
    t.take()
    a = node(20.0, parent=t.root)
    attach(t, a, 2)
    old = t.nodes[a].base
    t.update(box(32.0, 0.0))
    assert t.nodes[a].base > old
    assert t.nodes[a].base == a.cost + 1.65 * t.score(a.feature, False, t.goal, t.home, 24.0)
    t.update(box(10.0, 50.0))
    assert t.nodes[a].base == old


def test_waiting_route_can_be_invalidated_and_resumed():
    t = tree()
    t.take()
    a = node(20.0, parent=t.root)
    attach(t, a, 2)
    end = node(40.0, parent=a)
    t.hold(end, 3, np.linspace([20.0, 0.0, 50.0], [40.0, 0.0, 50.0], 26))
    t.update(box(30.0, 0.0))
    assert t.solution is None and a in t.nodes
    assert 3 in t.nodes[a].remaining and t.opened
