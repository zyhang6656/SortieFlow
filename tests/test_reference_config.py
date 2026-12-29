import math
from dynamics.reference import (
    DT,
    GRAVITY,
    BASE_MASS,
    BASE_INERTIA,
    IMU_MASS,
    AIRSPEED_MASS,
    GPS_MASS,
    ROTOR_MASS,
    ROTOR_POS,
    ROTOR_RPY,
    ROTOR_INERTIA,
    JOINT_LIMIT,
    SURFACE_INERTIA,
    MOTOR,
)


def test_world_physics_matches_px4_empty_world():
    assert DT == 0.004
    assert GRAVITY == (0.0, 0.0, -9.8066)


def test_link_masses_and_inertias_match_sdf():
    assert BASE_MASS == 1.5
    assert BASE_INERTIA == (0.197563, 0.1458929, 0.1477)
    assert IMU_MASS == 0.015
    assert AIRSPEED_MASS == 0.015
    assert GPS_MASS == 0.015
    assert ROTOR_MASS == 0.005
    assert ROTOR_POS == (0.3, 0.0, 0.0)
    assert ROTOR_RPY == (0.0, 1.57, 0.0)
    assert ROTOR_INERTIA == (9.75e-7, 0.000166704, 0.000167604)
    assert SURFACE_INERTIA == (1e-6, 1e-6, 1e-6)
    assert JOINT_LIMIT == (-0.53, 0.53)


def test_motor_parameters_match_sdf():
    assert MOTOR.time_constant_up == 0.0125
    assert MOTOR.time_constant_down == 0.025
    assert MOTOR.max_rot_velocity == 3500.0
    assert MOTOR.motor_constant == 8.54858e-6
    assert MOTOR.moment_constant == 0.01
    assert MOTOR.rotor_drag_coefficient == 8.06428e-5
    assert MOTOR.rolling_moment_coefficient == 1e-6
    assert MOTOR.rotor_velocity_slowdown_sim == 10.0
    assert MOTOR.max_relative_airspeed == 25.0
    assert MOTOR.turning_direction == -1.0


def test_ode_world_solver_reference_is_frozen_for_cross_sim_audit():
    from dynamics.reference import ODE_WORLD

    assert ODE_WORLD.solver_type == "quick"
    assert ODE_WORLD.iters == 10
    assert ODE_WORLD.sor == 1.3
    assert ODE_WORLD.cfm == 0.0
    assert ODE_WORLD.erp == 0.2
    assert ODE_WORLD.contact_max_correcting_vel == 100.0
    assert ODE_WORLD.contact_surface_layer == 0.001
