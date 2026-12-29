"""Lookahead guidance for the aircraft controller."""

import math
import jax.numpy as jnp


def guidance(position, velocity, path, index, *, lookahead=25.0, speed=15.0):
    points = jnp.arange(len(path))
    allowed = (points >= index) & (points <= index + 100)
    squared = jnp.sum((path - position) ** 2, axis=-1)
    closest = jnp.argmin(jnp.where(allowed, squared, jnp.inf))
    index = jnp.maximum(index, closest).astype(jnp.int32)
    lengths = jnp.concatenate(
        (jnp.zeros(1), jnp.cumsum(jnp.linalg.norm(jnp.diff(path, axis=0), axis=-1)))
    )
    target_index = jnp.minimum(jnp.searchsorted(lengths, lengths[index] + lookahead), len(path) - 1)
    reference = path[target_index]
    delta = reference - position
    horizontal = jnp.maximum(jnp.linalg.norm(delta[:2]), 1.0)
    heading = jnp.arctan2(velocity[1], velocity[0])
    desired = jnp.arctan2(delta[1], delta[0])
    error = jnp.arctan2(jnp.sin(desired - heading), jnp.cos(desired - heading))
    airspeed = jnp.linalg.norm(velocity[:2])
    bank = jnp.clip(
        -jnp.arctan2(2 * airspeed**2 * jnp.sin(error), 9.80665 * horizontal),
        -math.radians(50),
        math.radians(50),
    )
    gamma = jnp.clip(jnp.arctan2(delta[2], horizontal), math.radians(-5), math.radians(25))
    return jnp.stack((bank, gamma, jnp.asarray(speed))), index
