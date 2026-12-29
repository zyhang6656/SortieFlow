"""Native waypoint simulation shared by planning and flight tracking."""

import jax
import jax.numpy as jnp
from algorithms.common.constraints.task_gate import DIM
from algorithms.common.tracking.waypoint import waypoint_command

COMMANDS = 30


def _native_waypoint_kernel(engine, *, rolling_lookahead_m=None):
    from algorithms.common.rollout.equation_engine import make_kernel

    env = engine.env
    advance = make_kernel(env, native=True, full_observation=True)
    bank_limit = env.config["commands"]["roll_max_rad"]

    def candidate(initial, point, aim):
        start = env.observation_one(initial)["positions_enu"]

        def command(carry, _):
            state, arrival, captured = carry
            observation = env.observation_one(state)
            physical, control = waypoint_command(
                start,
                point,
                observation["positions_enu"],
                observation["velocities_enu"],
                observation["airspeed_m_s"],
                bank_limit,
                rolling_lookahead_m,
                xp=jnp,
            )
            state, trace = advance(state, physical[None])
            end = trace["positions_enu"][-1, :DIM]
            reached = (jnp.linalg.norm(end - point[:DIM]) <= 2.0) | (
                jnp.linalg.norm(end - aim[:DIM]) <= 2.0
            )
            arrival = jax.tree.map(
                lambda old, new: jnp.where(~captured & reached, new, old), arrival, state
            )
            return (state, arrival, captured | reached), (trace, control)

        (_, arrival, _), (traces, controls) = jax.lax.scan(
            command,
            (initial, initial, jnp.asarray(False)),
            None,
            length=COMMANDS,
        )
        return arrival, traces, controls

    return jax.jit(jax.vmap(candidate, in_axes=(None, 0, None)))
