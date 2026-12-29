"""Shared full-state node identity and ordered edge reconstruction."""

from dataclasses import dataclass
import numpy as np


def _key(x):
    values = x.copy()
    values[4] = (values[4] + np.pi) % (2 * np.pi) - np.pi
    key = tuple(
        np.rint(
            values
            / np.array(
                [3.0, 3.0, 2.0, 0.5, np.radians(5), np.radians(3), np.radians(5), np.radians(10)]
            )
        ).astype(int)
    )
    return key


def _join(edges):
    return {
        k: np.concatenate([edges[0]["trace"][k]] + [e["trace"][k][1:] for e in edges[1:]])
        for k in edges[0]["trace"]
    }


@dataclass(eq=False)
class Node:
    state: object
    feature: np.ndarray
    parent: object
    edges: list
    returning: bool
    cost: float


def route_to(node):
    groups = []
    while node.parent is not None:
        groups.append(node.edges)
        node = node.parent
    return [edge for group in reversed(groups) for edge in group]
