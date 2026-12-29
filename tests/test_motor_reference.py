import numpy as np
from dynamics.motor import motor_plugin_step
from dynamics.reference import MOTOR


def test_force_uses_previous_rotor_speed_then_filter_updates_joint_speed():
    out = motor_plugin_step(
        filter_state=0.0,
        joint_velocity_current=0.0,
        motor_ref=1750.0,
        rotor_linear_velocity_body=np.array([12.0, 0.0, 0.0]),
        wind_body=np.zeros(3),
        dt=0.004,
    )
    # Gazebo reads the existing joint velocity before updating the filter,
    # therefore the very first motor update produces no thrust.
    assert np.allclose(np.asarray(out.force_body), 0.0, atol=1e-12)
    assert np.allclose(np.asarray(out.parent_torque_body), 0.0, atol=1e-12)
    expected = (1.0 - np.exp(-0.004 / MOTOR.time_constant_up)) * 1750.0
    assert np.isclose(float(out.filter_state_next), expected)
    assert np.isclose(float(out.joint_velocity_next), MOTOR.turning_direction * expected / 10.0)


def test_axial_speed_scales_thrust_but_not_reaction_torque():
    # Use an already-spinning rotor so force is nonzero this step.
    omega = 1000.0
    joint_vel = MOTOR.turning_direction * omega / MOTOR.rotor_velocity_slowdown_sim
    out0 = motor_plugin_step(omega, joint_vel, omega, np.array([0.0, 0, 0]), np.zeros(3), 0.004)
    out20 = motor_plugin_step(omega, joint_vel, omega, np.array([20.0, 0, 0]), np.zeros(3), 0.004)
    assert float(out20.force_body[0]) < float(out0.force_body[0])
    assert np.isclose(float(out20.parent_torque_body[0]), float(out0.parent_torque_body[0]))


def test_thrust_direction_is_rotor_local_z_but_airdrag_axis_is_joint_axis():
    # The 1.57 rad pitch offsets rotor-local thrust (+Z) from the joint axis (+X).
    theta = 1.57
    thrust_dir = np.array([np.sin(theta), 0.0, np.cos(theta)])
    joint_axis = np.array([1.0, 0.0, 0.0])
    omega = 1000.0
    joint_vel = MOTOR.turning_direction * omega / MOTOR.rotor_velocity_slowdown_sim
    out = motor_plugin_step(
        omega,
        joint_vel,
        omega,
        rotor_linear_velocity_body=np.zeros(3),
        wind_body=np.zeros(3),
        dt=0.004,
        joint_axis_body=joint_axis,
        rotor_local_z_body=thrust_dir,
    )
    force = np.asarray(out.force_body)
    assert np.linalg.norm(force) > 0
    assert np.allclose(force / np.linalg.norm(force), thrust_dir, atol=1e-7)
    # Reaction torque is transformed by the same rotor orientation.
    tau = np.asarray(out.parent_torque_body)
    assert np.allclose(tau / np.linalg.norm(tau), thrust_dir, atol=1e-7)
