"""Free-flight model with negligible control surface masses.

Keep their rotational inertia and the native actuator and rotor timing. The
center of mass is then on the longitudinal axis and eliminating translation,
rotor spin and hinge velocities leaves a roll scalar and a pitch/yaw pair.
"""

import jax.numpy as jnp

from .equation_plant import EquationPlane, axis_rotation


class CompactEquationPlane(EquationPlane):
    def __init__(self, physics_dt, *, aero_integration, xml_path):
        if aero_integration != "explicit":
            raise ValueError("Compact equations require explicit aerodynamic integration")
        super().__init__(physics_dt, aero_integration=aero_integration, xml_path=xml_path)
        p = self.parameters
        self.center = p.mass[4] * p.anchor[4] / self.mass
        self.fixed_inertia = jnp.diag(p.inertia[:4].sum(axis=0) + p.inertia[5:].sum(axis=0))
        self.fixed_inertia += (
            p.mass[4]
            * (1 - p.mass[4] / self.mass)
            * jnp.array([0.0, p.anchor[4, 0] ** 2, p.anchor[4, 0] ** 2])
        )
        self.hinge_inertia = p.inertia[5:, 0, 0]
        self.hinge_axes = p.axis[5:]
        self.rotor_inertia = p.orientation[4] @ p.inertia[4] @ p.orientation[4].T

    def velocity_increment(
        self, qp, qv, ctrl, rotation, force_body, torque_body, h, wind_world, aero_drag_scale
    ):
        p = self.parameters
        omega = qv[3:6]
        rotor_rotation = axis_rotation(p.axis[4], qp[7])
        rotor = rotor_rotation @ self.rotor_inertia @ rotor_rotation.T
        spin = p.axis[4] * qv[6]
        rotor_gyro = rotor @ jnp.cross(omega, spin) + jnp.cross(
            omega + spin, rotor @ (omega + spin)
        )
        hinge_momentum = (self.hinge_inertia * qv[7:]) @ self.hinge_axes
        torque = (
            torque_body
            - jnp.cross(self.center, force_body)
            - rotor_gyro
            - jnp.cross(omega, self.fixed_inertia * omega + hinge_momentum)
        )

        # Eliminate the spin and six independently damped hinges from the
        # angular impulse system, keeping their reaction on the airframe.
        rotor_column = rotor[:, 0]
        rotor_force = -rotor_gyro[0]
        hinge_mass = self.hinge_inertia + h * p.damping[7:]
        hinge_force = p.actuator[7:] @ ctrl - p.stiffness[7:] * qp[8:] - p.damping[7:] * qv[7:]
        hinge_fraction = self.hinge_inertia / hinge_mass
        rhs = h * (
            torque
            - rotor_column * (rotor_force / rotor_column[0])
            - (hinge_fraction * hinge_force) @ self.hinge_axes
        )
        diag = self.fixed_inertia - (hinge_fraction * self.hinge_inertia) @ self.hinge_axes**2
        transverse = rotor[1:, 1:] - jnp.outer(rotor_column[1:], rotor_column[1:]) / rotor_column[0]
        yy = diag[1] + transverse[0, 0]
        zz = diag[2] + transverse[1, 1]
        yz = transverse[0, 1]
        det = yy * zz - yz**2
        dw = jnp.array(
            [rhs[0] / diag[0], (zz * rhs[1] - yz * rhs[2]) / det, (yy * rhs[2] - yz * rhs[1]) / det]
        )

        dv = h * p.gravity + rotation @ (
            h * (force_body / self.mass - jnp.cross(omega, jnp.cross(omega, self.center)))
            - jnp.cross(dw, self.center)
        )
        dspin = (h * rotor_force - rotor_column @ dw) / rotor_column[0]
        dhinges = (h * hinge_force - self.hinge_inertia * (self.hinge_axes @ dw)) / hinge_mass
        return jnp.concatenate((dv, dw, dspin[None], dhinges))
