"""PX4 Gazebo Classic plane parameters from commit f835e077."""

from __future__ import annotations
from typing import NamedTuple

REFERENCE_COMMIT = "f835e077d06eaf09a57d5152fcfb85244b53b77a"
DT = 0.004
GRAVITY = (0.0, 0.0, -9.8066)
MODEL_POSE = (0.0, 0.0, 0.246)


class ODEWorldParams(NamedTuple):
    solver_type: str = "quick"
    iters: int = 10
    sor: float = 1.3
    cfm: float = 0.0
    erp: float = 0.2
    contact_max_correcting_vel: float = 100.0
    contact_surface_layer: float = 0.001


ODE_WORLD = ODEWorldParams()

BASE_MASS = 1.5
BASE_INERTIA = (0.197563, 0.1458929, 0.1477)
BASE_COLLISION_POS = (0.0, 0.0, -0.07)
BASE_COLLISION_SIZE = (0.47, 0.47, 0.11)
BASE_VISUAL_POS = (0.07, 0.0, -0.08)
BASE_VISUAL_SCALE = (0.1, 0.1, 0.1)

IMU_MASS = 0.015
AIRSPEED_MASS = 0.015
GPS_MASS = 0.015
SENSOR_INERTIA = (1e-5, 1e-5, 1e-5)

ROTOR_MASS = 0.005
ROTOR_POS = (0.3, 0.0, 0.0)
ROTOR_RPY = (0.0, 1.57, 0.0)
ROTOR_INERTIA = (9.75e-7, 0.000166704, 0.000167604)
ROTOR_COLLISION_RADIUS = 0.1
ROTOR_COLLISION_LENGTH = 0.005
ROTOR_VISUAL_POS = (0.0, 0.0, -0.09)

SURFACE_MASS = 1e-8
SURFACE_INERTIA = (1e-6, 1e-6, 1e-6)
JOINT_LIMIT = (-0.53, 0.53)
JOINT_DAMPING = 1.0


class MotorParams(NamedTuple):
    time_constant_up: float = 0.0125
    time_constant_down: float = 0.025
    max_rot_velocity: float = 3500.0
    motor_constant: float = 8.54858e-06
    moment_constant: float = 0.01
    rotor_drag_coefficient: float = 8.06428e-05
    rolling_moment_coefficient: float = 1e-06
    rotor_velocity_slowdown_sim: float = 10.0
    max_relative_airspeed: float = 25.0
    turning_direction: float = -1.0  # turning_direction::CW
    reversible: bool = False
    motor_number: int = 4


MOTOR = MotorParams()


class SurfaceParams(NamedTuple):
    name: str
    cp: tuple[float, float, float]
    area: float
    alpha0: float
    control_gain: float
    upward: tuple[float, float, float] = (0.0, 0.0, 1.0)
    forward: tuple[float, float, float] = (1.0, 0.0, 0.0)
    cla: float = 4.752798721
    cda: float = 0.6417112299
    cma: float = 0.0
    alpha_stall: float = 0.3391428111
    cla_stall: float = -3.85
    cda_stall: float = -0.9233984055
    cma_stall: float = 0.0
    cm_delta: float = 0.0
    air_density: float = 1.2041


SURFACES = (
    SurfaceParams("left_wing", (-0.05, 0.45, 0.05), 0.6, 0.05984281113, -0.3),
    SurfaceParams("right_wing", (-0.05, -0.45, 0.05), 0.6, 0.05984281113, -0.3),
    SurfaceParams("left_flap", (-0.05, 0.15, 0.05), 0.6, 0.05984281113, -0.1),
    SurfaceParams("right_flap", (-0.05, -0.15, 0.05), 0.6, 0.05984281113, -0.1),
    SurfaceParams("elevator", (-0.5, 0.0, 0.0), 0.01, -0.2, -4.0),
    SurfaceParams("rudder", (-0.5, 0.0, 0.05), 0.02, 0.0, 0.8, upward=(0.0, 1.0, 0.0)),
)

# SDF link-frame inertial poses and joint anchors.
SURFACE_LINKS = {
    "left_elevon": {
        "joint": (-0.07, 0.4, 0.08),
        "inertial": (0.0, 0.3, 0.0),
        "axis": (0, 1, 0),
        "mesh": "left_aileron.obj",
    },
    "right_elevon": {
        "joint": (-0.07, -0.4, 0.08),
        "inertial": (0.0, -0.3, 0.0),
        "axis": (0, 1, 0),
        "mesh": "right_aileron.obj",
    },
    "left_flap": {
        "joint": (-0.07, 0.2, 0.08),
        "inertial": (0.0, 0.15, 0.0),
        "axis": (0, 1, 0),
        "mesh": "left_flap.obj",
    },
    "right_flap": {
        "joint": (-0.07, -0.2, 0.08),
        "inertial": (0.0, -0.15, 0.0),
        "axis": (0, 1, 0),
        "mesh": "right_flap.obj",
    },
    "elevator": {
        "joint": (-0.5, 0.0, 0.0),
        "inertial": (-0.5, 0.0, 0.0),
        "axis": (0, 1, 0),
        "mesh": "elevators.obj",
    },
    "rudder": {
        "joint": (-0.5, 0.0, 0.05),
        "inertial": (-0.5, 0.0, 0.05),
        "axis": (0, 0, 1),
        "mesh": "rudder.obj",
    },
}
