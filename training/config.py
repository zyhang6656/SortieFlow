"""Aircraft command limits and free-flight initialization."""

import math


def default_config():
    return {
        "rollout": dict(command_dt=0.012, horizon=4, execution_steps=2, episode_duration_s=0.048),
        "commands": dict(
            roll_max_rad=math.radians(50),
            gamma_min_rad=math.radians(-5),
            gamma_max_rad=math.radians(25),
            speed_min=10.0,
            speed_max=20.0,
            accel_min=-1.5,
            accel_max=5.0,
        ),
        "scene": dict(max_obstacles=24),
    }
