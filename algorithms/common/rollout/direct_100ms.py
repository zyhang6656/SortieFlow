"""Adapter for using the stand-alone 100 ms aircraft in a state search."""
import jax
import numpy as np

from dynamics.batching import grouped_rollout
from dynamics.direct_100ms import Aircraft100ms

from .rollout_engine import CommandRolloutEngine, feature_trace


class Direct100msEngine(CommandRolloutEngine):
    """Carry the aircraft and actuator state between consecutive planner edges."""

    trace_stride = 1

    def __init__(self, native, *, parallel=False):
        self.env = native.env
        self.obstacles, self.bounds = native.obstacles, native.bounds
        self.period = native.period
        if not np.isclose(self.period, Aircraft100ms.dt_s):
            raise ValueError('Direct aircraft dynamics require a 100 ms control period')
        self.max_commands = native.max_commands
        self.calls = 0
        self.model = Aircraft100ms.from_env(self.env)
        self.groups = 4 if parallel and jax.default_backend() == 'cpu' else 1

    def rollout(self, initial, commands):
        return grouped_rollout(self.model.rollout, initial, commands, self.groups)

    @staticmethod
    def initial_state(native_state):
        return np.asarray(Aircraft100ms.from_native(native_state))

    @staticmethod
    def observation_one(state):
        return dict(positions_enu=state[:3], velocities_enu=state[7:10])

    def features(self, state):
        state = np.asarray(state)
        w, x, y, z = np.moveaxis(state[..., 3:7], -1, 0)
        vx, vy, vz, p, q, r = np.moveaxis(state[..., 7:13], -1, 0)
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x*x + y*y))
        pitch = -np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        roll_rate = p - np.tan(pitch) * (q * np.sin(roll) + r * np.cos(roll))
        features = np.stack((np.linalg.norm(state[..., 7:10], axis=-1), np.arctan2(vy, vx),
                             np.arctan2(vz, np.hypot(vx, vy)), roll, roll_rate), axis=-1)
        return np.concatenate((state[..., :3], features), axis=-1)

    def run(self, initial, commands):
        path = np.asarray(self.rollout(initial, commands))
        return path[-1], feature_trace(self.features(path))

    def simulate_batch(self, initial, commands):
        path = np.asarray(self.rollout(initial, commands))
        features = self.features(path)
        return path[:, 1:], feature_trace(np.stack((features[:, :-1], features[:, 1:]), axis=2))
