import copy
import jax
import numpy as np
from training.rollout import MJXTrainingEnvironment


def sas_steps(world):
    native = world.engine.env
    config = copy.deepcopy(native.config)
    config.setdefault("physics", {})["dt"] = 0.002
    fine = MJXTrainingEnvironment(config, task=world.task, composed=True)
    assert (native.physics_steps, fine.physics_steps) == (25, 50)

    def build(env):
        @jax.jit
        def advance(state, command):
            return jax.lax.fori_loop(
                0, env.physics_steps, lambda _, x: env._physics_step(x, command), state
            )

        return advance

    return world.initial, build(native), build(fine), lambda x: x.plant_state.data.qpos[:3]


def replay_leg(start, advance, position, commands):
    state = start
    points = []
    for command in commands:
        state = advance(state, command)
        points.append(np.asarray(position(state)))
    return state, np.stack(points)
