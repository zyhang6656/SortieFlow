"""Equation rollouts with a JAX pullback into the Torch action network."""

import copy
import numpy as np
import torch
import jax
import jax.numpy as jnp
from dynamics.batching import grouped_rollout, map_groups


def flight_features(path):
    w, x, y, z = path[:, 3:7].T
    vx, vy, vz, p, q, r = path[:, 7:13].T
    phi = jnp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = -jnp.arcsin(jnp.clip(2 * (w * y - z * x), -1.0, 1.0))
    rate = p - jnp.tan(pitch) * (q * jnp.sin(phi) + r * jnp.cos(phi))
    return jnp.column_stack(
        (
            path[:, :3],
            jnp.linalg.norm(path[:, 7:10], axis=1),
            jnp.arctan2(vy, vx),
            jnp.arctan2(vz, jnp.hypot(vx, vy)),
            phi,
            rate,
        )
    )


class BlockAdjoint:
    """Save the state before every command, recompute its 25 microsteps locally."""

    def __init__(self, model, pack=None):
        self.pack = jax.jit(jax.vmap(pack)) if pack is not None else None
        self.groups = 2 if jax.default_backend() == "cpu" else 1

        def block(state, command):
            end, full = model.tick(state, command)
            return end, flight_features(full[None])[0]

        def step(state, command):
            end, features = block(state, command)
            return end, (features, state)

        def forward(x, commands):
            initial = model.unpack(model.complete(x))
            return jax.lax.scan(step, initial, commands.astype(x.dtype))[1]

        def reverse(states, commands, weights):
            def back(adj, inputs):
                state, command, weight = inputs
                _, pull = jax.vjp(block, state, command)
                # Carry the full internal adjoint across the command boundary.
                return pull((adj, weight))

            zero = jax.tree.map(lambda a: jnp.zeros_like(a[0]), states)
            dtype = states[0].dtype
            inputs = (states, commands.astype(dtype), weights.astype(dtype))
            return jax.lax.scan(back, zero, inputs, reverse=True)[1]

        self.forward = jax.jit(jax.vmap(forward))
        self.reverse = jax.jit(jax.vmap(reverse))

    def begin(self, state, u):
        x = state if self.pack is None else self.pack(state)
        n = self.groups if len(u) >= 64 and len(u) % self.groups == 0 else 1
        parts = map_groups(self.forward, np.split(x, n), np.split(u, n))
        paths, states = zip(*parts)
        return np.concatenate([np.asarray(p) for p in paths]), states

    def pull(self, states, u, g):
        n = len(states)
        parts = map_groups(self.reverse, states, np.split(u, n), np.split(g, n))
        return np.concatenate([np.asarray(p) for p in parts])


class Dynamics:
    def __call__(self, state, u):
        if not (torch.is_grad_enabled() and u.requires_grad):
            path = grouped_rollout(self.forward, state, host(u), self.inference_groups)
            return torch.tensor(np.asarray(path), device=u.device, dtype=u.dtype)
        return _Simulate.apply(u, state, self)


def host(x):
    return x.detach().cpu().numpy().astype(np.float64, copy=False)


class _Simulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, state, dyn):
        ctx.save_for_backward(u)
        if dyn.adjoint is None:
            ctx.state, ctx.pull = state, dyn.pull
            path = dyn.forward(state, host(u))
        else:
            # Each outstanding autograd call owns its own boundary states.
            path, ctx.state = dyn.adjoint.begin(state, host(u))
            ctx.pull = dyn.adjoint.pull
        return torch.tensor(np.asarray(path), device=u.device, dtype=u.dtype)

    @staticmethod
    def backward(ctx, g):
        (u,) = ctx.saved_tensors
        du = ctx.pull(ctx.state, host(u), host(g))
        return torch.tensor(np.asarray(du), device=u.device, dtype=u.dtype), None, None


class PackedDynamics(Dynamics):
    def __init__(self):
        from dynamics.direct_100ms import Aircraft100ms
        from training.config import default_config
        from training.rollout import MJXTrainingEnvironment

        env = MJXTrainingEnvironment(default_config())
        quick = Aircraft100ms.from_env(env)
        self.adjoint = BlockAdjoint(quick)
        self.inference_groups = 4 if jax.default_backend() == "cpu" else 1

        def one(state, commands):
            return flight_features(quick.rollout(state, commands)[1:])

        def pull(state, commands, grad):
            return jax.vjp(lambda u: one(state, u), commands)[1](grad)[0]

        self.forward = jax.jit(jax.vmap(one))
        self.pull = jax.jit(jax.vmap(pull))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
