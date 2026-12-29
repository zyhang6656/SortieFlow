import numpy as np
import jax.numpy as jnp

from env.fixedwing_env import native_ctrl_to_px4_controls


def test_native_ctrl_maps_to_frozen_px4_channel_layout():
    # [aileron, elevator, rudder, throttle]
    ctrl = jnp.array([0.2, -0.1, 0.15, 0.6])
    u = np.asarray(native_ctrl_to_px4_controls(ctrl))
    expected = np.zeros(9)
    expected[2] = 0.15
    expected[4] = 0.6
    expected[5] = -0.2
    expected[6] = 0.2
    expected[7] = -0.1
    np.testing.assert_allclose(u, expected, rtol=0, atol=1e-12)


def test_native_ctrl_clips_surface_and_throttle_ranges():
    ctrl = jnp.array([1.0, -1.0, 2.0, 2.0])
    u = np.asarray(native_ctrl_to_px4_controls(ctrl))
    assert u[5] == -0.53
    assert u[6] == 0.53
    assert u[7] == -0.53
    assert u[2] == 0.53
    assert u[4] == 1.0


def test_native_ctrl_path_is_identical_to_existing_common_px4_mapping():
    from interfaces.aircraft_api import (
        AircraftCommand,
        command_to_native_ctrl,
        command_to_px4_controls,
    )

    commands = [
        AircraftCommand(0.0, 0.0, 0.0, 0.0),
        AircraftCommand(0.2, -0.1, 0.15, 0.6),
        AircraftCommand(-0.53, 0.53, -0.4, 1.0),
        AircraftCommand(2.0, -2.0, 2.0, 3.0),
    ]
    for command in commands:
        old_path = np.asarray(command_to_px4_controls(command))
        new_path = np.asarray(native_ctrl_to_px4_controls(command_to_native_ctrl(command)))
        np.testing.assert_allclose(new_path, old_path, rtol=0, atol=1e-12)
