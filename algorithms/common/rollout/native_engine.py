"""Continuous native aircraft rollout."""

import numpy as np
from functools import partial


class NativeEdgeEngine:
    def __init__(self, env, max_commands=10):
        import jax
        import jax.numpy as jnp
        from training.rollout import actual_contact_count

        if not env.composed or env.plant.aero_integration != "explicit":
            raise ValueError("requires composed explicit MJX environment")
        self.env = env
        self.max_commands = max_commands
        self.period = float(env.config["rollout"]["command_dt"])
        self.dt = float(env.plant.dt)
        self.obstacles = {k: np.asarray(v) for k, v in env.obstacles.items()}
        self.bounds = np.array(
            [env.task.scene.length_m, env.task.scene.width_m, env.task.scene.height_m]
        )

        def observe(st):
            ps = st.plant_state
            return dict(
                **env.observation_one(st),
                time_s=ps.data.time,
                contact_count=actual_contact_count(ps.data),
                qpos=ps.data.qpos,
                qvel=ps.data.qvel,
                actuator_ctrl=ps.data.ctrl,
                motor_filter_state=ps.motor_filter_state,
                motor_ref_current=ps.motor_ref_current,
            )

        @partial(jax.jit, static_argnums=(2,))
        def run_exact(initial, command, ticks):
            def step(st, _):
                st = env._physics_step(st, command)
                return st, observe(st)

            final, trace = jax.lax.scan(step, initial, None, length=ticks * env.physics_steps)
            first = observe(initial)
            return final, {k: jnp.concatenate([first[k][None], v]) for k, v in trace.items()}

        self.run = run_exact

    def features(self, state):
        o = {k: np.asarray(v) for k, v in self.env.observation_one(state).items()}
        v = o["velocities_enu"]
        phi = float(o["roll_rad"])
        w, x, y, z = o["quaternion_frd_ned"]
        theta = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        p, q, r = o["angular_velocity_frd"]
        phidot = p + np.tan(theta) * (q * np.sin(phi) + r * np.cos(phi))
        return np.array(
            [
                *o["positions_enu"],
                float(o["airspeed_m_s"]),
                np.arctan2(v[1], v[0]),
                float(o["flight_path_rad"]),
                phi,
                phidot,
            ]
        )
