"""Coordinated-flight planning model calibrated from the benchmark aircraft."""

from dataclasses import dataclass

import numpy as np

from dynamics.reference import GRAVITY, MOTOR
from algorithms.common.constraints.limits import FixedWingPlanningConstraints


@dataclass(frozen=True)
class FlightModel:
    mass: float
    speeds: np.ndarray
    lift_coefficients: np.ndarray
    drag_coefficients: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rate_limits: np.ndarray
    calibration: dict
    gravity: float = -GRAVITY[2]
    minimum_turn_radius: float = FixedWingPlanningConstraints().minimum_turn_radius_m
    max_load_factor: float = 1.0 / np.cos(np.deg2rad(50.0)) + 0.2

    @classmethod
    def calibrate(cls, mass, commands, *, gamma_enabled=True):
        """Fit the project's surface loads at each native straight-flight trim."""
        import jax
        import jax.numpy as jnp
        from scipy.optimize import brentq

        from dynamics.aero import aero_wrench_body
        from training.initialization import training_trim

        speeds = np.linspace(commands["speed_min"], commands["speed_max"], 6)
        alpha_min, alpha_max = np.deg2rad([-6.0, 14.0])
        angles = np.linspace(alpha_min, alpha_max, 31)

        def loads(speed, alpha, surfaces):
            cosine, sine = jnp.cos(alpha), jnp.sin(alpha)
            zeros = jnp.zeros(3)
            force, _ = aero_wrench_body(
                speed * jnp.array([cosine, 0.0, -sine]), zeros, zeros, surfaces
            )
            return jnp.array(
                [sine * force[0] + cosine * force[2], -cosine * force[0] + sine * force[2]]
            )

        lifts, drags, trim_angles, trim_thrusts, trim_drags = [], [], [], [], []
        with jax.default_device(jax.devices("cpu")[0]):
            sample = jax.jit(jax.vmap(loads, in_axes=(None, 0, None)))
            for speed in speeds:
                trim = training_trim(float(speed), mass)
                aileron, elevator, rudder = trim.aileron_rad, trim.elevator_rad, trim.rudder_rad
                surfaces = jnp.array([-aileron, aileron, 0.0, 0.0, elevator, rudder])
                alpha = -trim.pitch_y_rad
                lift, drag = np.asarray(sample(speed, angles, surfaces)).T / speed**2
                lift_fit = np.polynomial.polynomial.polyfit(angles, lift, 1)
                drag_fit = np.polynomial.polynomial.polyfit(angles, drag, 2)
                exact_lift, exact_drag = (
                    np.asarray(sample(speed, jnp.array([alpha]), surfaces))[0] / speed**2
                )
                lift_fit[0] += exact_lift - np.polynomial.polynomial.polyval(alpha, lift_fit)
                drag_fit[0] += exact_drag - np.polynomial.polynomial.polyval(alpha, drag_fit)
                lifts.append(lift_fit)
                drags.append(drag_fit)
                trim_angles.append(alpha)
                trim_thrusts.append(cls.thrust_capacity(speed, alpha) * trim.throttle**2)
                trim_drags.append(exact_drag * speed**2)

        gamma_bounds = (
            (commands["gamma_min_rad"], commands["gamma_max_rad"]) if gamma_enabled else (0.0, 0.0)
        )
        roll_max = commands["roll_max_rad"]
        # Size the planning thrust bound to the command envelope. The motor's
        # full-throttle force at 10 m/s exceeds the configured acceleration.
        forward_force = max(trim_drags) + mass * (
            commands["accel_max"] - GRAVITY[2] * np.sin(gamma_bounds[1])
        )
        thrust_limit = min(
            cls.thrust_capacity(speeds[0], alpha_max), forward_force / np.cos(alpha_max)
        )
        lift_coefficients = np.asarray(lifts)
        load_factor = 1.0 / np.cos(roll_max) + 0.2
        normal_force_limit = -mass * GRAVITY[2] * load_factor

        def worst_minimum_speed_load(alpha):
            lift_per_speed_squared = lift_coefficients[:, 0] + lift_coefficients[:, 1] * alpha
            thrust_normal = thrust_limit * max(0.0, np.sin(alpha))
            return speeds[0] ** 2 * np.max(lift_per_speed_squared) + thrust_normal

        # The PSCP lift linearization freezes a coefficient from any speed in
        # this fit. Calibrate the angle bound so each allowed coefficient can
        # satisfy the load envelope at minimum speed.
        if worst_minimum_speed_load(alpha_max) > normal_force_limit:
            alpha_max = brentq(
                lambda alpha: worst_minimum_speed_load(alpha) - normal_force_limit,
                alpha_min,
                alpha_max,
            )
        lower = np.array([speeds[0], -np.inf, gamma_bounds[0], alpha_min, -roll_max, 0.0])
        upper = np.array([speeds[-1], np.inf, gamma_bounds[1], alpha_max, roll_max, thrust_limit])
        # The controller enforces actuator limits during tracking.
        slew = np.r_[np.deg2rad([25.0, 70.0]), 25.0]
        report = dict(
            speed_samples_m_s=speeds.tolist(),
            trim_alpha_rad=trim_angles,
            trim_thrust_n=trim_thrusts,
            planning_thrust_max_n=float(thrust_limit),
            planning_alpha_bounds_rad=[float(alpha_min), float(alpha_max)],
            planning_rate_limits=slew.tolist(),
        )
        model = cls(
            mass,
            speeds,
            lift_coefficients,
            np.asarray(drags),
            lower,
            upper,
            slew,
            report,
            max_load_factor=load_factor,
        )
        level = np.zeros((len(speeds), 9))
        level[:, 3], level[:, 6], level[:, 8] = speeds, trim_angles, trim_thrusts
        rates = model.rates(level, np.zeros((len(speeds), 3)))
        residual = np.stack((rates[:, 3], speeds * rates[:, 5]), axis=1)
        report["level_acceleration_rms_m_s2"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        return model

    @staticmethod
    def thrust_capacity(speed, alpha):
        axial_speed = np.asarray(speed) * np.cos(alpha)
        return (
            MOTOR.motor_constant
            * MOTOR.max_rot_velocity**2
            * np.clip(1.0 - axial_speed / MOTOR.max_relative_airspeed, 0.0, 1.0)
        )

    def _polynomial(self, coefficients, speed, alpha):
        fitted = [np.interp(speed, self.speeds, column) for column in coefficients.T]
        return np.polynomial.polynomial.polyval(alpha, np.array(fitted), tensor=False)

    def lift(self, speed, alpha):
        return np.asarray(speed) ** 2 * self._polynomial(self.lift_coefficients, speed, alpha)

    def drag(self, speed, alpha):
        return np.asarray(speed) ** 2 * np.maximum(
            0.0, self._polynomial(self.drag_coefficients, speed, alpha)
        )

    def maximum_level_acceleration(self, speed):
        """Longitudinal acceleration at available maximum thrust and level lift."""
        from scipy.optimize import brentq

        def force_residual(alpha):
            thrust = min(self.upper[-1], self.thrust_capacity(speed, alpha))
            return self.lift(speed, alpha) + thrust * np.sin(alpha) - self.mass * self.gravity

        alpha = brentq(force_residual, self.lower[3], self.upper[3])
        thrust = min(self.upper[-1], self.thrust_capacity(speed, alpha))
        return float((thrust * np.cos(alpha) - self.drag(speed, alpha)) / self.mass)

    def rates(self, state, control):
        speed, heading, gamma, alpha, bank, thrust = np.moveaxis(np.asarray(state)[..., 3:], -1, 0)
        cos_gamma = np.cos(gamma)
        normal = (self.lift(speed, alpha) + thrust * np.sin(alpha)) / self.mass
        acceleration = (thrust * np.cos(alpha) - self.drag(speed, alpha)) / self.mass
        rates = np.stack(
            (
                speed * cos_gamma * np.cos(heading),
                speed * cos_gamma * np.sin(heading),
                speed * np.sin(gamma),
                acceleration - self.gravity * np.sin(gamma),
                -normal * np.sin(bank) / (speed * cos_gamma),
                (normal * np.cos(bank) - self.gravity * cos_gamma) / speed,
            ),
            axis=-1,
        )
        return np.concatenate((rates, np.broadcast_to(control, rates.shape[:-1] + (3,))), axis=-1)

    def flat_state(self, positions, velocities, accelerations):
        """Recover the reference state from position and its derivatives."""
        velocity, acceleration = np.asarray(velocities), np.asarray(accelerations)
        speed = np.linalg.norm(velocity, axis=-1)
        x, y, z = np.moveaxis(velocity, -1, 0)
        heading = np.arctan2(y, x)
        gamma = np.arctan2(z, np.hypot(x, y))
        sine, cosine = np.sin(heading), np.cos(heading)
        climb_sine, climb_cosine = np.sin(gamma), np.cos(gamma)
        east, north, up = np.moveaxis(acceleration, -1, 0)
        along = (east * cosine + north * sine) * climb_cosine + up * climb_sine
        lateral = -east * sine + north * cosine
        vertical = -(east * cosine + north * sine) * climb_sine + up * climb_cosine
        tangential = self.mass * (along + self.gravity * climb_sine)
        vertical += self.gravity * climb_cosine
        normal = self.mass * np.hypot(lateral, vertical)
        bank = np.arctan2(-lateral, vertical)
        if np.any(np.hypot(x, y) < 1e-8):
            raise ValueError("IDF flatness is singular at zero horizontal speed")
        alpha = np.interp(speed, self.speeds, self.calibration["trim_alpha_rad"])
        lift_slope = speed**2 * np.interp(speed, self.speeds, self.lift_coefficients[:, 1])
        drag_linear = np.interp(speed, self.speeds, self.drag_coefficients[:, 1])
        drag_quadratic = np.interp(speed, self.speeds, self.drag_coefficients[:, 2])
        # Equation (18) in force units, solved by Newton iteration on the
        # forward-flight branch. Bounds on alpha are enforced by local PSCP.
        for _ in range(40):
            tan = np.tan(alpha)
            drag = self.drag(speed, alpha)
            residual = self.lift(speed, alpha) + (tangential + drag) * tan - normal
            if np.max(np.abs(residual), initial=0.0) <= 1e-8:
                break
            drag_slope = np.where(
                drag > 0.0, speed**2 * (drag_linear + 2.0 * drag_quadratic * alpha), 0.0
            )
            derivative = lift_slope + drag_slope * tan + (tangential + drag) * (1.0 + tan**2)
            step = np.divide(
                residual, derivative, out=np.zeros_like(residual), where=abs(derivative) > 1e-12
            )
            alpha = np.clip(alpha - np.clip(step, -0.25, 0.25), -np.pi / 2 + 1e-5, np.pi / 2 - 1e-5)
        else:
            raise ValueError("IDF flatness angle-of-attack inversion did not converge")
        thrust = (tangential + self.drag(speed, alpha)) / np.cos(alpha)
        states = np.stack((speed, heading, gamma, alpha, bank, thrust), axis=-1)
        return np.concatenate((positions, states), axis=-1)


def observe(engine, state):
    """Project the simulation state onto the planner state convention."""
    from env.fixedwing_env import quat_wxyz_to_matrix

    plant = engine.env.plant
    data = state.plant_state.data
    sample = np.asarray(engine.features(state))
    quaternion = data.qpos[plant.base_qpos_adr + 3 : plant.base_qpos_adr + 7]
    velocity_enu = data.qvel[plant.base_dof_adr : plant.base_dof_adr + 3]
    velocity = np.asarray(quat_wxyz_to_matrix(quaternion).T @ velocity_enu)
    alpha = np.arctan2(-velocity[2], velocity[0])
    rotor_speed = float(data.qvel[plant.rotor_dof_adr]) * MOTOR.rotor_velocity_slowdown_sim
    thrust = (
        MOTOR.motor_constant
        * rotor_speed**2
        * np.clip(1.0 - abs(velocity[0]) / MOTOR.max_relative_airspeed, 0.0, 1.0)
    )
    return np.r_[sample[:6], alpha, sample[6], thrust]
