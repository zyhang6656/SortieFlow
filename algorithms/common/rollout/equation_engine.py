"""Free-flight edge integration using the same command loop as the MJX reference."""

import copy

import jax
import jax.numpy as jnp

from dynamics.equation_plant import Data, EquationPlane
from algorithms.common.rollout.native_engine import NativeEdgeEngine
from algorithms.common.rollout.rollout_engine import CommandRolloutEngine
from interfaces.mjx_adapter import MJXAircraftAdapter
from training.rollout import actual_contact_count


def equation_state(state):
    data = state.plant_state.data
    if (data.qpos.shape, data.qvel.shape, data.ctrl.shape) != ((14,), (13,), (5,)):
        raise ValueError("unexpected aircraft coordinate layout")
    reduced = Data(data.qpos, data.qvel, data.ctrl, data.time)
    return state._replace(plant_state=state.plant_state._replace(data=reduced))


def make_kernel(env, *, native, full_observation=False):
    def observe(state):
        obs = env.observation_one(state)
        trace = dict(
            positions_enu=obs["positions_enu"],
            airspeed_m_s=obs["airspeed_m_s"],
            roll_rad=obs["roll_rad"],
            flight_path_rad=obs["flight_path_rad"],
            contact_count=actual_contact_count(state.plant_state.data) if native else jnp.int32(0),
        )
        if full_observation:
            trace.update(
                time_s=state.plant_state.data.time,
                velocities_enu=obs["velocities_enu"],
                quaternion_frd_ned=obs["quaternion_frd_ned"],
                angular_velocity_frd=obs["angular_velocity_frd"],
            )
        return trace

    @jax.jit
    def run(state, commands):
        def step(state, command):
            state = env._physics_step(state, command)
            return state, observe(state)

        first = observe(state)
        inputs = jnp.repeat(commands, env.physics_steps, axis=0)
        state, trace = jax.lax.scan(step, state, inputs)
        return state, jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), first, trace)

    return run


class EquationEngine(CommandRolloutEngine):
    features = NativeEdgeEngine.features
    initial_state = staticmethod(equation_state)
    plant_type = EquationPlane

    def __init__(self, native):
        self.env = copy.copy(native.env)
        plant = native.env.plant
        if plant.aero_integration != "explicit":
            raise ValueError("expected the explicit waypoint mission profile")
        self.env.plant = self.plant_type(
            plant.dt, aero_integration="explicit", xml_path=plant.xml_path
        )
        self.env.adapter = MJXAircraftAdapter(self.env.plant)
        self.obstacles, self.bounds = native.obstacles, native.bounds
        self.period = native.period
        self.trace_stride = self.env.physics_steps
        self.run = make_kernel(self.env, native=False)
