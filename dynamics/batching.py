"""Ordered CPU execution for independent flight trajectories."""

from concurrent.futures import ThreadPoolExecutor

import jax
import numpy as np


# Threads start lazily, and are shared across missions. Only independent batch
# slices go to the pool. The full time sequence always stays on one worker.
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="flight")


def map_groups(fn, *groups):
    if len(groups[0]) == 1:
        return [fn(*(group[0] for group in groups))]
    x64 = jax.config.x64_enabled

    def run(args):
        # JAX precision overrides are local to the submitting thread.
        with jax.enable_x64(x64):
            return fn(*args)

    return list(_pool.map(run, zip(*groups, strict=True)))


def grouped_rollout(fn, initial, commands, groups):
    """Run host batches in order. Preserve ordinary JAX semantics for traced inputs."""
    if (
        groups == 1
        or not isinstance(initial, np.ndarray)
        or not isinstance(commands, np.ndarray)
        or initial.ndim != 2
        or len(initial) < 32
        or len(initial) % groups
    ):
        return fn(initial, commands)

    def run(x, u):
        return np.asarray(fn(x, u))

    return np.concatenate(map_groups(run, np.split(initial, groups), np.split(commands, groups)))
