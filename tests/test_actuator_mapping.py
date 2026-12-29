import numpy as np
from dynamics.actuators import map_px4_controls


def test_px4_control_channel_mapping_is_not_collapsed_to_five_axes():
    u = np.zeros(9, dtype=float)
    u[2] = 0.21
    u[3] = 0.32
    u[4] = 0.40
    u[5] = 0.11
    u[6] = -0.12
    u[7] = 0.13
    u[8] = -0.34
    c = map_px4_controls(u, armed=True)
    assert np.isclose(c.rudder, 0.21)
    assert np.isclose(c.motor_ref, 1400.0)
    assert np.isclose(c.left_aileron, 0.11)
    assert np.isclose(c.right_aileron, -0.12)
    assert np.isclose(c.elevator, 0.13)
    assert np.isclose(c.left_flap, -0.32)
    assert np.isclose(c.right_flap, 0.34)


def test_disarmed_channels_are_zero():
    u = np.ones(9)
    c = map_px4_controls(u, armed=False)
    assert c.motor_ref == 0
    assert np.allclose(c.deflections(), 0)
