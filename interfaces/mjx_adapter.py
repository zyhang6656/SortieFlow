"""Frame and control conversions for the MJX aircraft."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

try:
    from .aircraft_api import (
        AircraftObservation,
        AircraftCommand,
        enu_to_ned,
        flu_to_frd,
        quat_flu_enu_to_frd_ned,
        command_to_native_ctrl,
    )
    from ..env.fixedwing_env import quat_wxyz_to_matrix
except ImportError:  # project root on sys.path
    from interfaces.aircraft_api import (
        AircraftObservation,
        AircraftCommand,
        enu_to_ned,
        flu_to_frd,
        quat_flu_enu_to_frd_ned,
        command_to_native_ctrl,
    )
    from env.fixedwing_env import quat_wxyz_to_matrix


class MJXAircraftState(NamedTuple):
    """Plant state and local ENU reset origin."""

    plant_state: object
    origin_enu: jnp.ndarray


class MJXAircraftAdapter:
    """Convert observation frames and write actuator commands to MuJoCo data.ctrl."""

    def __init__(self, plant):
        self.plant = plant
        self.base_qpos_adr = int(plant.base_qpos_adr)
        self.base_dof_adr = int(plant.base_dof_adr)

    def reset(self, *args, **kwargs) -> MJXAircraftState:
        plant_state = self.plant.reset(*args, **kwargs)
        a = self.base_qpos_adr
        origin_enu = jnp.asarray(plant_state.data.qpos[a : a + 3])
        return MJXAircraftState(plant_state, origin_enu)

    def observe(
        self,
        state: MJXAircraftState,
        *,
        wind_world_enu=(0.0, 0.0, 0.0),
    ) -> AircraftObservation:
        data = state.plant_state.data
        a = self.base_qpos_adr
        d = self.base_dof_adr

        position_enu = data.qpos[a : a + 3]
        quat_flu_to_enu = data.qpos[a + 3 : a + 7]
        velocity_enu = data.qvel[d : d + 3]
        omega_flu = data.qvel[d + 3 : d + 6]

        R_flu_to_enu = quat_wxyz_to_matrix(quat_flu_to_enu)
        wind_enu = jnp.asarray(wind_world_enu, dtype=velocity_enu.dtype)
        velocity_flu = R_flu_to_enu.T @ velocity_enu
        wind_flu = R_flu_to_enu.T @ wind_enu
        true_airspeed = jnp.linalg.norm(velocity_flu - wind_flu)

        return AircraftObservation(
            position_ned=enu_to_ned(position_enu - state.origin_enu),
            velocity_ned=enu_to_ned(velocity_enu),
            quaternion_wxyz=quat_flu_enu_to_frd_ned(quat_flu_to_enu),
            angular_velocity_frd=flu_to_frd(omega_flu),
            true_airspeed_m_s=true_airspeed,
        )

    def contact_count(self, state: MJXAircraftState):
        """Return the current MJX contact count for the composed scene."""
        from scenes.collision import contact_count, forward_scene

        data = forward_scene(self.plant.model, state.plant_state.data)
        return contact_count(data)

    def step(
        self,
        state: MJXAircraftState,
        command: AircraftCommand,
        *,
        armed=True,
        wind_world_enu=(0.0, 0.0, 0.0),
        motor_failure_number=0,
    ) -> MJXAircraftState:
        ctrl = command_to_native_ctrl(command)
        plant_state_with_ctrl = self.plant.set_ctrl(state.plant_state, ctrl)
        plant_state_next = self.plant.step_ctrl(
            plant_state_with_ctrl,
            armed=armed,
            wind_world=wind_world_enu,
            motor_failure_number=motor_failure_number,
        )
        return MJXAircraftState(plant_state_next, state.origin_enu)
