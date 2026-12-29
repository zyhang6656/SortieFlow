"""Apply time-varying commands to the MJX aircraft."""

from __future__ import annotations

import math
import jax.numpy as jnp

from control.high_level import (
    HighLevelCommand,
    AnalyticControllerGains,
    analytic_high_level_control,
    quaternion_to_roll,
    flight_path_angle_from_velocity_ned,
)
from env.fixedwing_env import FixedWingMJXFidelity
from interfaces.mjx_adapter import MJXAircraftAdapter, MJXAircraftState
from training.scenarios import trim_task, obstacle_arrays
from training.initialization import training_trim, training_trim_schedule


def actual_contact_count(data):
    """Count contacts with valid geometry IDs and nonpositive separation."""
    contact = data._impl.contact
    valid = jnp.all(contact.geom >= 0, axis=-1)
    return jnp.sum(valid & (contact.dist <= 0.0), dtype=jnp.int32)


class MJXTrainingEnvironment:
    """Simulate free flight or enable building contacts in a composed scene."""

    def __init__(self, config, *, task=None, composed=False):
        self.config = config
        self.task = task or trim_task()
        self.composed = bool(composed)
        physics = config.get("physics", {})
        self.plant = FixedWingMJXFidelity(
            surface_actuation="native",
            scene=self.task.scene if composed else None,
            aero_integration=physics.get("aero_integration", "explicit"),
            physics_dt=physics.get("dt"),
        )
        self.adapter = MJXAircraftAdapter(self.plant)
        self.gains = AnalyticControllerGains()
        self.mass = float(self.plant.mj_model.body_mass.sum())
        self.schedule = training_trim_schedule(self.mass)
        ratio = config["rollout"]["command_dt"] / self.plant.dt
        self.physics_steps = (
            math.ceil(ratio - 1e-12)
            if self.plant.aero_integration == "linear_implicit"
            else round(ratio)
        )
        if self.physics_steps < 1 or (
            self.plant.aero_integration == "explicit"
            and not math.isclose(
                self.physics_steps * self.plant.dt, config["rollout"]["command_dt"], abs_tol=1e-10
            )
        ):
            raise ValueError(
                "command_dt must be a positive multiple of the reference physical timestep"
            )
        self.obstacles = {
            k: jnp.asarray(v)
            for k, v in obstacle_arrays(
                self.task, config["scene"]["max_obstacles"], canonical=True
            ).items()
        }

    def _reset_one(self, position, heading, speed, sideslip=0.0):
        state = self.plant.reset_trimmed(
            training_trim(float(speed), self.mass), altitude_m=float(position[2])
        )
        a, d = self.plant.base_qpos_adr, self.plant.base_dof_adr
        qp, qv = state.data.qpos, state.data.qvel
        start = jnp.asarray(position, dtype=qp.dtype)
        # Rz(heading) * Ry(trim pitch), in the plant's FLU/ENU convention.
        h = heading / 2
        w, x, y, z = qp[a + 3 : a + 7]
        c, s = jnp.cos(h), jnp.sin(h)
        quat = jnp.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w))
        velocity = speed * jnp.array(
            [jnp.cos(heading + sideslip), jnp.sin(heading + sideslip), 0.0], dtype=qv.dtype
        )
        qp = qp.at[a : a + 3].set(start).at[a + 3 : a + 7].set(quat)
        qv = qv.at[d : d + 3].set(velocity)
        state = state._replace(data=state.data.replace(qpos=qp, qvel=qv))
        return MJXAircraftState(state, start)

    def observation_one(self, state):
        obs = self.adapter.observe(state)
        a, d = self.plant.base_qpos_adr, self.plant.base_dof_adr
        return {
            "positions_enu": state.plant_state.data.qpos[a : a + 3],
            "velocities_enu": state.plant_state.data.qvel[d : d + 3],
            "quaternion_frd_ned": obs.quaternion_wxyz,
            "angular_velocity_frd": obs.angular_velocity_frd,
            "airspeed_m_s": obs.true_airspeed_m_s,
            "roll_rad": quaternion_to_roll(obs.quaternion_wxyz),
            "flight_path_rad": flight_path_angle_from_velocity_ned(obs.velocity_ned),
        }

    def _physics_step(self, state, command, index=None):
        obs = self.adapter.observe(state)
        low, _ = analytic_high_level_control(
            obs, HighLevelCommand(*command), self.schedule, self.gains, mass_kg=self.mass
        )
        if self.plant.aero_integration == "linear_implicit":
            from interfaces.aircraft_api import command_to_native_ctrl

            dt = (
                jnp.minimum(
                    self.plant.dt, self.config["rollout"]["command_dt"] - index * self.plant.dt
                )
                if index is not None
                else self.plant.dt
            )
            ps = self.plant.set_ctrl(state.plant_state, command_to_native_ctrl(low))
            return MJXAircraftState(self.plant.step_ctrl(ps, dt=dt), state.origin_enu)
        return self.adapter.step(state, low)
