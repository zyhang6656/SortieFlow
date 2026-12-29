"""Literal JAX port of PX4 Gazebo Classic LiftDragPlugin for plane.sdf.jinja."""

from __future__ import annotations
import jax
import jax.numpy as jnp
from .reference import SurfaceParams, SURFACES

EPS = 1e-12


@jax.custom_jvp
def _signed_planar_angle(sin_angle, cos_angle):
    """Keep the literal plugin value; differentiate the signed angle geometrically.

    Both arguments are projections of the same unit vector in the surface plane.
    Rounding cos_angle to +/-1 must not turn the derivative into 0 * infinity.
    """
    signed = jnp.where(sin_angle >= 0.0, 1.0, -1.0)
    return signed * jnp.arccos(cos_angle)


@_signed_planar_angle.defjvp
def _signed_planar_angle_jvp(primals, tangents):
    sine, cosine = primals
    dsine, dcosine = tangents
    # d atan2(sine, cosine), equal to d(signed acos) on the unit circle.
    # The inactive zero-vector case has zero contribution to the applied wrench.
    denominator = jnp.maximum(sine * sine + cosine * cosine, EPS * EPS)
    derivative = (cosine * dsine - sine * dcosine) / denominator
    return _signed_planar_angle(sine, cosine), derivative


def _unit(v):
    n = jnp.linalg.norm(v)
    return v / jnp.maximum(n, EPS)


def _coefficients(s, alpha, cos_sweep, control_angle):
    cl_mid = s.cla * alpha
    cl_hi = jnp.maximum(0.0, s.cla * s.alpha_stall + s.cla_stall * (alpha - s.alpha_stall))
    cl_lo = jnp.minimum(0.0, -s.cla * s.alpha_stall + s.cla_stall * (alpha + s.alpha_stall))
    cl = (
        jnp.where(alpha > s.alpha_stall, cl_hi, jnp.where(alpha < -s.alpha_stall, cl_lo, cl_mid))
        * cos_sweep
    )
    cl = cl + s.control_gain * control_angle

    cd_mid = s.cda * alpha
    cd_hi = s.cda * s.alpha_stall + s.cda_stall * (alpha - s.alpha_stall)
    cd_lo = -s.cda * s.alpha_stall + s.cda_stall * (alpha + s.alpha_stall)
    cd = (
        jnp.where(alpha > s.alpha_stall, cd_hi, jnp.where(alpha < -s.alpha_stall, cd_lo, cd_mid))
        * cos_sweep
    )

    cm_mid = s.cma * alpha
    cm_hi = jnp.maximum(0.0, s.cma * s.alpha_stall + s.cma_stall * (alpha - s.alpha_stall))
    cm_lo = jnp.minimum(0.0, -s.cma * s.alpha_stall + s.cma_stall * (alpha + s.alpha_stall))
    cm = (
        jnp.where(alpha > s.alpha_stall, cm_hi, jnp.where(alpha < -s.alpha_stall, cm_lo, cm_mid))
        * cos_sweep
    )
    return cl, jnp.abs(cd), cm + s.cm_delta * control_angle


def surface_wrench_body(
    v_body, omega_body, wind_body, control_angle, s: SurfaceParams, *, aero_drag_scale=1.0
):
    """One LiftDragPlugin update, with optional dimensionless CD scaling."""
    v_body = jnp.asarray(v_body)
    omega_body = jnp.asarray(omega_body)
    wind_body = jnp.asarray(wind_body)
    cp = jnp.asarray(s.cp, dtype=v_body.dtype)
    forward = _unit(jnp.asarray(s.forward, dtype=v_body.dtype))
    upward = _unit(jnp.asarray(s.upward, dtype=v_body.dtype))

    # WorldLinearVel(cp) transformed back to base axes.
    vel = v_body + jnp.cross(omega_body, cp) - wind_body
    speed = jnp.linalg.norm(vel)
    vel_i = _unit(vel)

    spanwise = _unit(jnp.cross(forward, upward))
    sin_sweep = jnp.clip(jnp.dot(spanwise, vel_i), -1.0, 1.0)
    sweep = jnp.arcsin(sin_sweep)
    # asin already returns [-pi/2, pi/2], exactly the range enforced by C++ loop.
    cos_sweep = jnp.sqrt(jnp.maximum(0.0, 1.0 - jnp.sin(sweep) ** 2))

    vel_ld = vel - jnp.dot(vel, spanwise) * spanwise
    speed_ld = jnp.linalg.norm(vel_ld)
    drag_dir = -_unit(vel_ld)
    lift_dir = _unit(jnp.cross(spanwise, vel_ld))
    moment_dir = spanwise

    cos_alpha = jnp.clip(jnp.dot(lift_dir, upward), -1.0, 1.0)
    sin_alpha = jnp.dot(lift_dir, forward)
    alpha = s.alpha0 + _signed_planar_angle(sin_alpha, cos_alpha)
    alpha = jnp.where(jnp.abs(alpha) > 0.5 * jnp.pi, alpha - jnp.sign(alpha) * jnp.pi, alpha)

    q = 0.5 * s.air_density * speed_ld * speed_ld

    cl, cd, cm = _coefficients(s, alpha, cos_sweep, jnp.asarray(control_angle))
    cd = cd * jnp.asarray(aero_drag_scale, dtype=v_body.dtype)

    lift = cl * q * s.area * lift_dir
    drag = cd * q * s.area * drag_dir
    force = lift + drag
    plugin_torque = cm * q * s.area * moment_dir
    # AddForceAtRelativePosition plus AddTorque.
    moment_about_base_cog = jnp.cross(cp, force) + plugin_torque

    valid = (speed > 0.01) & (jnp.dot(forward, vel) > 0.0) & (speed_ld > EPS)
    force = jnp.where(valid, force, jnp.zeros_like(force))
    moment_about_base_cog = jnp.where(
        valid, moment_about_base_cog, jnp.zeros_like(moment_about_base_cog)
    )
    return force, moment_about_base_cog


def aero_wrench_body(v_body, omega_body, wind_body, deflections, *, aero_drag_scale=1.0):
    d = jnp.asarray(deflections)
    f = jnp.zeros(3, dtype=d.dtype)
    m = jnp.zeros(3, dtype=d.dtype)
    for i, s in enumerate(SURFACES):
        fi, mi = surface_wrench_body(
            v_body, omega_body, wind_body, d[i], s, aero_drag_scale=aero_drag_scale
        )
        f = f + fi
        m = m + mi
    return f, m


_SURFACE_COLUMNS = tuple(zip(*(surface[1:] for surface in SURFACES), strict=True))


def planar_airframe_wrench_body(v_body, omega_body, deflections):
    """Evaluate all six frozen surfaces in still air using their planar velocities."""
    profiles = SurfaceParams(
        "airframe", *(jnp.asarray(column, dtype=v_body.dtype) for column in _SURFACE_COLUMNS)
    )
    spanwise = jnp.cross(profiles.forward, profiles.upward)
    velocity = v_body + jnp.cross(omega_body, profiles.cp)
    planar = velocity - jnp.sum(velocity * spanwise, axis=-1, keepdims=True) * spanwise
    plane_squared = jnp.sum(planar**2, axis=-1)
    speed_squared = jnp.sum(velocity**2, axis=-1)
    forward = jnp.sum(velocity * profiles.forward, axis=-1)
    valid = (speed_squared > 0.01**2) & (forward > 0.0) & (plane_squared > EPS**2)
    lift_normal = jnp.cross(spanwise, planar)
    sine = jnp.sum(lift_normal * profiles.forward, axis=-1)
    cosine = jnp.sum(lift_normal * profiles.upward, axis=-1)
    alpha = profiles.alpha0 + jnp.arctan2(
        jnp.where(valid, sine, 0.0), jnp.where(valid, cosine, 1.0)
    )
    alpha = jnp.where(jnp.abs(alpha) > 0.5 * jnp.pi, alpha - jnp.sign(alpha) * jnp.pi, alpha)
    speed = jnp.sqrt(jnp.where(valid, speed_squared, 1.0))
    plane_speed = jnp.sqrt(jnp.where(valid, plane_squared, 1.0))
    cl, cd, cm = _coefficients(profiles, alpha, plane_speed / speed, deflections)
    weight = jnp.where(valid, 0.5 * profiles.air_density * profiles.area * plane_speed, 0.0)
    force = weight[:, None] * (cl[:, None] * lift_normal - cd[:, None] * planar)
    torque = jnp.cross(profiles.cp, force) + (weight * plane_speed * cm)[:, None] * spanwise
    return force.sum(axis=0), torque.sum(axis=0)
