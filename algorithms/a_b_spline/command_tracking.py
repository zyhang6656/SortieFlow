"""Shared trajectory tracking and command encoding."""

import numpy as np

NATIVE_GAMMA_MARGIN_DEG = 0.5


def _angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def tracking_command(reference, actual):
    position_error = reference[:3] - actual[:3]
    heading = reference[4]
    forward = np.array([np.cos(heading), np.sin(heading)])
    cross = forward[0] * position_error[1] - forward[1] * position_error[0]
    target_heading = heading + np.arctan2(cross, 12.0)
    roll = reference[7] - 0.85 * _angle(target_heading - actual[4])
    gamma = reference[5] + np.arctan2(position_error[2], 18.0)
    speed = reference[3] + 0.12 * (forward @ position_error[:2])
    return roll, gamma, speed


def _command_encoder(engine):
    import jax
    import jax.numpy as jnp

    from training.commands import decode_commands, project_controls

    config = engine.env.config["commands"]
    projection = dict(
        config, accel_min=config["accel_min"] + 1e-8, accel_max=config["accel_max"] - 1e-8
    )
    gamma_margin = min(
        np.deg2rad(NATIVE_GAMMA_MARGIN_DEG), -config["gamma_min_rad"], config["gamma_max_rad"]
    )

    @jax.jit
    def encode(roll, gamma, speed, previous):
        gamma = jnp.clip(
            gamma, config["gamma_min_rad"] + gamma_margin, config["gamma_max_rad"] - gamma_margin
        )
        gamma_scale = jnp.where(gamma >= 0.0, config["gamma_max_rad"], -config["gamma_min_rad"])
        speed = jnp.clip(speed, config["speed_min"] + 0.12, config["speed_max"] - 0.2)
        raw = jnp.stack(
            (
                roll / config["roll_max_rad"],
                gamma / gamma_scale,
                2.0 * (speed - config["speed_min"]) / (config["speed_max"] - config["speed_min"])
                - 1.0,
            )
        )
        control = project_controls(
            raw[None, None],
            previous[None],
            projection,
            engine.period,
            engine.env.task.gamma_enabled,
        )[0, 0]
        return control, decode_commands(control, config)

    return encode
