"""Free-flight dynamics for the seven coupled hinges in the aircraft MJCF.

The model omits contact forces and soft joint limits.
"""

from pathlib import Path
from typing import NamedTuple
import xml.etree.ElementTree as ET
import numpy as np
import jax
import jax.numpy as jnp
from env.fixedwing_env import FixedWingMJXFidelity, StepState, quat_wxyz_to_matrix
from dynamics.wrench import compute_plugin_loads
from dynamics.aero import aero_wrench_body
from dynamics.actuators import map_px4_controls


class Data(NamedTuple):
    qpos: object
    qvel: object
    ctrl: object
    time: object

    def replace(self, **kwargs):
        return self._replace(**kwargs)


class Parameters(NamedTuple):
    mass: object
    inertia: object
    orientation: object
    anchor: object
    com: object
    axis: object
    joint: object
    gravity: object
    damping: object
    actuator: object
    stiffness: object


def skew(v):
    x, y, z = jnp.moveaxis(v, -1, 0)
    zero = jnp.zeros_like(x)
    return jnp.stack(
        [jnp.stack([zero, -z, y], -1), jnp.stack([z, zero, -x], -1), jnp.stack([-y, x, zero], -1)],
        -2,
    )


def axis_rotation(axis, angle):
    k = skew(axis)
    return (
        jnp.eye(3)
        + jnp.sin(angle)[..., None, None] * k
        + (1 - jnp.cos(angle))[..., None, None] * (k @ k)
    )


def load_parameters(path):
    from scipy.spatial.transform import Rotation

    root = ET.parse(path).getroot()
    base = root.find("worldbody/body")
    bodies = [base] + list(base.findall("body"))
    if [body.get("name") for body in bodies] != [
        "base_link",
        "plane/imu_link",
        "airspeed::link",
        "gps::link",
        "rotor_puller",
        "left_elevon",
        "right_elevon",
        "left_flap",
        "right_flap",
        "elevator",
        "rudder",
    ]:
        raise ValueError("Equation backend requires the native frozen body ordering")
    if any(body.findall("body") for body in bodies[1:]):
        raise ValueError("Equation backend requires the frozen direct-child body tree")

    def vector(element, name, default):
        return np.fromstring(element.get(name, default), sep=" ")

    def rotation(element):
        if "quat" in element.attrib:
            q = vector(element, "quat", "1 0 0 0")
            return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        return Rotation.from_euler("XYZ", vector(element, "euler", "0 0 0")).as_matrix()

    fields = [[] for _ in range(6)]
    joint_index = []
    joint = 0
    damping = np.zeros(13)
    names = {}
    for index, body in enumerate(bodies):
        inertial = body.find("inertial")
        hinge = body.find("joint") if index else None
        ori = np.eye(3) if index == 0 else rotation(body)
        a = np.array([1.0, 0.0, 0.0])
        if hinge is not None:
            if hinge.get("type", "hinge") != "hinge" or np.any(vector(hinge, "pos", "0 0 0")):
                raise ValueError("Only the native origin-centred hinges are supported")
            names[hinge.get("name")] = joint
            a = ori @ vector(hinge, "axis", "0 0 1")
            a /= np.linalg.norm(a)
            damping[6 + joint] = float(hinge.get("damping", "0"))
            joint_index.append(joint)
            joint += 1
        else:
            joint_index.append(-1)
        ri = rotation(inertial)
        inertia = ri @ np.diag(vector(inertial, "diaginertia", "0 0 0")) @ ri.T
        values = [
            float(inertial.get("mass")),
            inertia,
            ori,
            np.zeros(3) if index == 0 else vector(body, "pos", "0 0 0"),
            vector(inertial, "pos", "0 0 0"),
            a,
        ]
        for field, value in zip(fields, values):
            field.append(value)
    if joint != 7:
        raise ValueError("Expected rotor and six native hinges")
    actuator = np.zeros((13, 4))
    stiffness = np.zeros(13)
    for index, item in enumerate(root.find("actuator")):
        if index == 4:
            continue
        d = 6 + names[item.get("joint")]
        gear = float(item.get("gear", "1"))
        kp = float(item.get("kp"))
        actuator[d, index] = kp * gear
        stiffness[d] = kp * gear**2
    values = fields[:6] + [
        joint_index,
        vector(root.find("option"), "gravity", "0 0 -9.8066"),
        damping,
        actuator,
        stiffness,
    ]
    return Parameters(*(jnp.asarray(value) for value in values))


def mechanics(p, qp, qv):
    """Return M and (gravity - velocity bias) in native generalized coordinates."""
    rotation = quat_wxyz_to_matrix(qp[3:7])
    active = p.joint >= 0
    index = jnp.maximum(p.joint, 0)
    angle = jnp.where(active, qp[7 + index], 0.0)
    rate = jnp.where(active, qv[6 + index], 0.0)
    body = axis_rotation(p.axis, angle) @ p.orientation
    offset = jnp.einsum("bij,bj->bi", body, p.com)
    r = p.anchor + offset
    spin = jnp.cross(p.axis, offset)
    dof = jax.nn.one_hot(index, 7) * active[:, None]
    n = len(p.mass)
    jv = jnp.concatenate(
        [jnp.broadcast_to(rotation.T, (n, 3, 3)), -skew(r), spin[:, :, None] * dof[:, None, :]],
        axis=-1,
    )
    jw = jnp.concatenate(
        [
            jnp.zeros((n, 3, 3)),
            jnp.broadcast_to(jnp.eye(3), (n, 3, 3)),
            p.axis[:, :, None] * dof[:, None, :],
        ],
        axis=-1,
    )
    inertia = body @ p.inertia @ jnp.swapaxes(body, -1, -2)
    mass = jnp.einsum("bki,b,bkj->ij", jv, p.mass, jv) + jnp.einsum(
        "bki,bkl,blj->ij", jw, inertia, jw
    )
    omega = qv[3:6]
    acc = jnp.cross(omega, jnp.cross(omega, r)) + 2 * jnp.cross(omega, spin) * rate[:, None]
    acc += jnp.cross(p.axis, spin) * rate[:, None] ** 2
    w = omega + p.axis * rate[:, None]
    angular_bias = jnp.cross(omega, p.axis) * rate[:, None]
    torque = jnp.einsum("bij,bj->bi", inertia, angular_bias) + jnp.cross(
        w, jnp.einsum("bij,bj->bi", inertia, w)
    )
    force = jnp.einsum("bki,bk->i", jv, p.mass[:, None] * (rotation.T @ p.gravity - acc))
    force -= jnp.einsum("bki,bk->i", jw, torque)
    return mass, force


def integrate_quaternion(q, omega, h):
    angle = jnp.sqrt(jnp.maximum(jnp.sum(omega**2), 1e-24)) * h
    delta = jnp.concatenate(
        [jnp.cos(angle / 2)[None], omega * (h / 2) * jnp.sinc(angle / (2 * jnp.pi))]
    )
    w, x = q[0], q[1:]
    v, y = delta[0], delta[1:]
    result = jnp.concatenate([(w * v - jnp.dot(x, y))[None], w * y + v * x + jnp.cross(x, y)])
    return result / jnp.linalg.norm(result)


class EquationPlane(FixedWingMJXFidelity):
    """Reuse pure control/reset helpers; never call the MJX superclass initializer."""

    def __init__(self, physics_dt=0.05, *, aero_integration="linear_implicit", xml_path=None):
        if not 0 < float(physics_dt) <= 0.05:
            raise ValueError("physics_dt must be in (0,.05]")
        self.xml_path = Path(__file__).resolve().parents[1] / "model/plane_native_surfaces_005.xml"
        if aero_integration not in ("explicit", "linear_implicit"):
            raise ValueError("unsupported aerodynamic integration")
        if xml_path is not None:
            self.xml_path = Path(xml_path)
        self.parameters = load_parameters(self.xml_path)
        self.mass = float(jnp.sum(self.parameters.mass))
        self.dt = float(physics_dt)
        self.surface_actuation = "native"
        self.aero_integration = aero_integration
        self.base_qpos_adr = self.base_dof_adr = 0
        self.rotor_qpos_adr = 7
        self.rotor_dof_adr = 6
        self.surface_qpos_adrs = jnp.arange(8, 14)
        self.surface_dof_adrs = jnp.arange(7, 13)

    def reset(
        self,
        position=(0.0, 0.0, 0.246),
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        linear_velocity_world=(0.0, 0.0, 0.0),
        angular_velocity_body=(0.0, 0.0, 0.0),
    ):
        qp = jnp.zeros(14).at[:3].set(jnp.array(position)).at[3:7].set(jnp.array(quaternion_wxyz))
        qv = (
            jnp.zeros(13)
            .at[:3]
            .set(jnp.array(linear_velocity_world))
            .at[3:6]
            .set(jnp.array(angular_velocity_body))
        )
        return StepState(Data(qp, qv, jnp.zeros(5), jnp.array(0.0)), jnp.array(0.0), jnp.array(0.0))

    def joint_limit_excess(self, state):
        """Return the maximum hinge angle excess in radians."""
        return jnp.maximum(jnp.max(jnp.abs(state.data.qpos[8:14])) - 0.53, 0.0)

    def step(
        self,
        state,
        actuator_controls,
        *,
        armed=True,
        wind_world=(0.0, 0.0, 0.0),
        motor_failure_number=0,
        motor_load_scale=1.0,
        aero_drag_scale=1.0,
        dt=None,
    ):
        h = self.dt if dt is None else dt
        p = self.parameters
        data = state.data
        qp = data.qpos
        qv = data.qvel
        rotation = quat_wxyz_to_matrix(qp[3:7])
        wind = rotation.T @ jnp.asarray(wind_world)
        surfaces = qp[8:14]
        loads = compute_plugin_loads(
            rotation.T @ qv[:3],
            qv[3:6],
            wind,
            surfaces,
            state.motor_filter_state,
            qv[6],
            state.motor_ref_current,
            h,
            rotor_joint_position_current=qp[7],
            motor_failure_number=motor_failure_number,
            motor_load_scale=motor_load_scale,
            aero_drag_scale=aero_drag_scale,
        )
        # Preserve the reference callback ordering and native rotor SetVelocity.
        qv = qv.at[6].set(loads.rotor_joint_velocity_next)
        force_body = loads.base_force_body + loads.rotor_force_body
        torque_body = loads.base_torque_body + jnp.cross(p.anchor[4], loads.rotor_force_body)
        velocity = qv + self.velocity_increment(
            qp, qv, data.ctrl[:4], rotation, force_body, torque_body, h, wind_world, aero_drag_scale
        )
        position = qp.at[:3].add(h * velocity[:3])
        position = position.at[3:7].set(integrate_quaternion(qp[3:7], velocity[3:6], h))
        position = position.at[7:].add(h * velocity[6:])
        command = map_px4_controls(actuator_controls, armed)
        return StepState(
            data.replace(qpos=position, qvel=velocity, time=data.time + h),
            loads.motor_filter_state_next,
            command.motor_ref,
        )

    def velocity_increment(
        self, qp, qv, ctrl, rotation, force_body, torque_body, h, wind_world, aero_drag_scale
    ):
        p = self.parameters
        mass, force = mechanics(p, qp, qv)
        force = force.at[:3].add(rotation @ force_body)
        force = force.at[3:6].add(torque_body)
        force += p.actuator @ ctrl - p.stiffness * jnp.concatenate([jnp.zeros(6), qp[7:]])
        force -= p.damping * qv
        wind_world = jnp.asarray(wind_world)

        def wrench(velocity, angle):
            r = rotation @ (jnp.eye(3) + skew(angle))
            f, m = aero_wrench_body(
                r.T @ velocity[:3],
                velocity[3:],
                r.T @ wind_world,
                qp[8:14],
                aero_drag_scale=aero_drag_scale,
            )
            return jnp.concatenate([r @ f, m])

        effective = mass + h * jnp.diag(p.damping)
        if self.aero_integration == "linear_implicit":
            jv, jr = jax.jacfwd(wrench, argnums=(0, 1))(qv[:6], jnp.zeros(3))
            jac = jv.at[:, 3:6].add(h * jr)
            force = force.at[:6].add(h * jr @ qv[3:6])
            effective = effective.at[:6, :6].add(-h * jac)
        return jnp.linalg.solve(effective, h * force)
