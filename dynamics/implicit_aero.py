"""One linearly implicit aerodynamic update using the native articulated mass.

Linearize velocity and body rotation together:
  delta_theta = h (omega + delta_omega)
  delta_Q = J_v delta_v + J_theta delta_theta.
Solve the resulting articulated velocity system and feed delta_Q back as an
equivalent external load to native MJX Euler. Freezing rotation while changing
world velocity invents a body-frame inflow change in a coordinated turn.
Each step uses a first-order Rosenbrock update.
"""

import jax
import jax.numpy as jnp
from mujoco.mjx._src import support
from .aero import aero_wrench_body


def _skew(vector):
    x, y, z = vector
    return jnp.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def step_linear_implicit(plant, model, data, rotation, surfaces, wind_body, drag_scale):
    d = plant.base_dof_adr
    h = model.opt.timestep
    wind_world = rotation @ wind_body

    def wrench(velocity, angle):
        perturbed = rotation @ (jnp.eye(3) + _skew(angle))
        force, torque = aero_wrench_body(
            perturbed.T @ velocity[:3],
            velocity[3:],
            perturbed.T @ wind_world,
            surfaces,
            aero_drag_scale=drag_scale,
        )
        # Translational free-joint velocities are world-frame; angular are body-frame.
        return jnp.concatenate((perturbed @ force, torque))

    jac, pose_jac = jax.jacfwd(wrench, argnums=(0, 1))(data.qvel[d : d + 6], jnp.zeros(3))
    jac = jac.at[:, 3:6].add(h * pose_jac)
    pose_force = h * pose_jac @ data.qvel[d + 3 : d + 6]
    prepared = plant.mjx.forward(model, data)
    mass = support.full_m(model, prepared)
    from mujoco.mjx._src.types import DisableBit

    damping = (
        jnp.zeros_like(model.dof_damping)
        if model.opt.disableflags & DisableBit.EULERDAMP
        else model.dof_damping
    )
    effective = mass + h * jnp.diag(damping)
    full_jac = jnp.zeros_like(mass).at[d : d + 6, d : d + 6].set(jac)
    force = (prepared.qfrc_smooth + prepared.qfrc_constraint).at[d : d + 6].add(pose_force)
    delta = jnp.linalg.solve(effective - h * full_jac, h * force)
    correction = jac @ delta[d : d + 6] + pose_force
    applied = data.xfrc_applied.at[plant.base_body_id, :3].add(correction[:3])
    applied = applied.at[plant.base_body_id, 3:].add(rotation @ correction[3:])
    return plant.mjx.step(model, data.replace(xfrc_applied=applied))
