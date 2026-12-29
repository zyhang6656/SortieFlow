from __future__ import annotations
import jax.numpy as jnp
from mujoco import mjx


def forward_scene(model, data):
    return mjx.forward(model, data)


def contact_count(data) -> jnp.ndarray:
    return jnp.sum(data._impl.contact.geom[:, 0] >= 0)


def collision_count(data):
    return contact_count(data)


def has_collision(data):
    return contact_count(data) > 0
