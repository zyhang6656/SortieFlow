"""Apply PX4 aerodynamic loads, motor loads and actuator commands in MJX."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp

if __package__ and "." in __package__:
    from ..dynamics.reference import DT, MODEL_POSE, JOINT_LIMIT, MOTOR
    from ..dynamics.wrench import compute_plugin_loads
    from ..dynamics.actuators import map_px4_controls
    from ..dynamics.trim import trim_quaternion_wxyz, trim_surface_deflections
else:
    # Support running examples with the fidelity-project root on sys.path.
    from dynamics.reference import DT, MODEL_POSE, JOINT_LIMIT, MOTOR
    from dynamics.wrench import compute_plugin_loads
    from dynamics.actuators import map_px4_controls
    from dynamics.trim import trim_quaternion_wxyz, trim_surface_deflections


NATIVE_CONTROL_NAMES = ("aileron", "elevator", "rudder", "throttle")
KINEMATIC_ACTUATOR_NAMES = ("aileron", "elevator", "rudder", "throttle")
NATIVE_ACTUATOR_NAMES = (
    "left_aileron",
    "right_aileron",
    "elevator",
    "rudder",
    "throttle",
)


def unified_ctrl_to_native_actuators(ctrl):
    """Map Unified Aircraft API ctrl=[aileron,elevator,rudder,throttle]
    to the five MuJoCo actuator controls.

    Both aileron actuators receive the same logical command.  The opposite
    gear signs in MJCF produce left=-aileron and right=+aileron.
    """
    u4 = jnp.asarray(ctrl)
    if u4.shape != (4,):
        raise ValueError("unified ctrl must have shape (4,): [aileron,elevator,rudder,throttle]")
    return jnp.stack((u4[0], u4[0], u4[1], u4[2], u4[3]))


def native_actuators_to_unified_ctrl(ctrl):
    """Recover the four-channel Unified Aircraft API control vector."""
    u5 = jnp.asarray(ctrl)
    if u5.shape != (5,):
        raise ValueError(
            "native actuator ctrl must have shape (5,): "
            "[left_aileron,right_aileron,elevator,rudder,throttle]"
        )
    return jnp.stack((u5[0], u5[2], u5[3], u5[4]))


def native_ctrl_to_px4_controls(ctrl):
    """Map [aileron, elevator, rudder, throttle] to PX4 control channels."""
    u4 = jnp.asarray(ctrl)
    if u4.shape != (4,):
        raise ValueError("native ctrl must have shape (4,): [aileron,elevator,rudder,throttle]")

    lo = jnp.asarray(JOINT_LIMIT[0], dtype=u4.dtype)
    hi = jnp.asarray(JOINT_LIMIT[1], dtype=u4.dtype)
    aileron = jnp.clip(u4[0], lo, hi)
    elevator = jnp.clip(u4[1], lo, hi)
    rudder = jnp.clip(u4[2], lo, hi)
    throttle = jnp.clip(u4[3], jnp.asarray(0.0, dtype=u4.dtype), jnp.asarray(1.0, dtype=u4.dtype))

    px4 = jnp.zeros((9,), dtype=u4.dtype)
    px4 = px4.at[2].set(rudder)
    px4 = px4.at[4].set(throttle)
    px4 = px4.at[5].set(-aileron)
    px4 = px4.at[6].set(aileron)
    px4 = px4.at[7].set(elevator)
    return px4


SURFACE_JOINT_NAMES = (
    "left_elevon_joint",
    "right_elevon_joint",
    "left_flap_joint",
    "right_flap_joint",
    "elevator_joint",
    "rudder_joint",
)


def quat_wxyz_to_matrix(q):
    """Return body->world rotation for a MuJoCo wxyz quaternion."""
    q = jnp.asarray(q)
    q = q / jnp.maximum(jnp.linalg.norm(q), 1e-15)
    w, x, y, z = q
    return jnp.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=q.dtype,
    )


def gazebo_position_kinematic_joint_rates(omega_body):
    """Hinge rates implied by Gazebo ``SetPosition(..., false)``.

    Gazebo Classic's ``Link::MoveFrame`` sets the child world twist to zero
    when ``preserveWorldVelocity`` is false.  A MuJoCo hinge state must remain
    on the joint-constraint manifold, so the exactly representable component
    of that reset is the negative projection of the parent angular velocity
    onto the hinge axis.  The plane has five +Y hinges and one +Z rudder hinge.
    """
    w = jnp.asarray(omega_body)
    return jnp.stack((-w[1], -w[1], -w[1], -w[1], -w[1], -w[2]))


def set_joint_positions_kinematic(
    qpos, qvel, qpos_addresses, qvel_addresses, targets, target_joint_rates
):
    """Apply the representable part of Gazebo ``position_kinematic``.

    Joint coordinates are teleported to the command, and hinge rates are set
    to the values induced by Gazebo's zero-child-world-twist operation.
    """
    qp = jnp.asarray(qpos)
    qv = jnp.asarray(qvel)
    qpa = jnp.asarray(qpos_addresses, dtype=jnp.int32)
    qva = jnp.asarray(qvel_addresses, dtype=jnp.int32)
    val = jnp.asarray(targets, dtype=qp.dtype)
    rates = jnp.asarray(target_joint_rates, dtype=qv.dtype)
    return qp.at[qpa].set(val), qv.at[qva].set(rates)


def _resolve_default_xml_path(root: Path, xml_path, surface_actuation: str) -> Path:
    """Select the reference or native-surface MJCF."""
    if surface_actuation not in ("kinematic", "native"):
        raise ValueError("surface_actuation must be 'kinematic' or 'native'")
    if xml_path is not None:
        return Path(xml_path)
    filename = "plane.xml" if surface_actuation == "kinematic" else "plane_native_surfaces.xml"
    return root / "model" / filename


def apply_surface_actuation_mode(
    qpos, qvel, qpos_addresses, qvel_addresses, targets, target_joint_rates, mode: str
):
    """Apply the kinematic surface semantics or defer to native actuators.

    In ``native`` mode the MuJoCo position actuators consume ``data.ctrl`` during
    ``mjx.step``; the plugin bridge must therefore leave the surface joint state
    untouched.
    """
    if mode == "kinematic":
        return set_joint_positions_kinematic(
            qpos, qvel, qpos_addresses, qvel_addresses, targets, target_joint_rates
        )
    if mode == "native":
        return qpos, qvel
    raise ValueError("surface actuation mode must be 'kinematic' or 'native'")


class StepState(NamedTuple):
    data: object
    motor_filter_state: jnp.ndarray
    motor_ref_current: jnp.ndarray


class FixedWingMJXFidelity:
    """Reference-fidelity MJX plant driven by PX4 actuator-control channels."""

    aero_integration = "explicit"

    def __init__(
        self,
        xml_path: str | Path | None = None,
        *,
        surface_actuation: str = "kinematic",
        scene=None,
        aero_integration="explicit",
        physics_dt=None,
    ):
        try:
            import mujoco
            from mujoco import mjx
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("Install mujoco and mujoco-mjx.") from exc

        self.mujoco = mujoco
        self.mjx = mjx
        self.dt = DT
        root = Path(__file__).resolve().parents[1]
        if aero_integration not in ("explicit", "linear_implicit"):
            raise ValueError("unknown aerodynamic integration mode")
        self.aero_integration = aero_integration
        if aero_integration == "linear_implicit" and xml_path is None:
            if surface_actuation != "native":
                raise ValueError("linear_implicit profile requires native surfaces")
            xml_path = root / "model" / "plane_native_surfaces_005.xml"
        self.surface_actuation = surface_actuation
        self.xml_path = _resolve_default_xml_path(root, xml_path, surface_actuation)
        self.scene = scene

        mesh_dir = self.xml_path.parent / "meshes"
        missing = [
            name
            for name in (
                "body.obj",
                "left_aileron.obj",
                "right_aileron.obj",
                "left_flap.obj",
                "right_flap.obj",
                "elevators.obj",
                "rudder.obj",
                "iris_prop_ccw.obj",
            )
            if not (mesh_dir / name).exists()
        ]
        if missing:
            raise FileNotFoundError("Missing PX4 meshes: " + ", ".join(missing))

        if scene is None:
            self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        else:
            from scenes.aircraft_scene import compose_aircraft_scene_xml

            scene_xml = compose_aircraft_scene_xml(scene, self.xml_path)
            assets = {f"meshes/{path.name}": path.read_bytes() for path in mesh_dir.glob("*.obj")}
            self.mj_model = mujoco.MjModel.from_xml_string(scene_xml, assets)
        if physics_dt is not None:
            if not 0 < float(physics_dt) <= 0.05:
                raise ValueError("physics_dt must be in (0,.05]")
            self.mj_model.opt.timestep = float(physics_dt)
        self.dt = float(self.mj_model.opt.timestep)
        if (
            aero_integration == "linear_implicit"
            and self.mj_model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER
        ):
            raise ValueError("linear_implicit aerodynamic update requires Euler native integration")
        self.model = mjx.put_model(self.mj_model, impl="jax")

        self.base_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.rotor_body_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "rotor_puller"
        )
        self.base_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "base_free"
        )
        self.rotor_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "rotor_puller_joint"
        )
        self.base_qpos_adr = int(self.mj_model.jnt_qposadr[self.base_joint_id])
        self.base_dof_adr = int(self.mj_model.jnt_dofadr[self.base_joint_id])
        self.rotor_qpos_adr = int(self.mj_model.jnt_qposadr[self.rotor_joint_id])
        self.rotor_dof_adr = int(self.mj_model.jnt_dofadr[self.rotor_joint_id])
        self.surface_joint_ids = [
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in SURFACE_JOINT_NAMES
        ]
        self.surface_qpos_adrs = jnp.asarray(
            [int(self.mj_model.jnt_qposadr[j]) for j in self.surface_joint_ids], dtype=jnp.int32
        )
        self.surface_dof_adrs = jnp.asarray(
            [int(self.mj_model.jnt_dofadr[j]) for j in self.surface_joint_ids], dtype=jnp.int32
        )

        self.native_control_names = NATIVE_CONTROL_NAMES
        self.native_actuator_names = (
            NATIVE_ACTUATOR_NAMES
            if self.surface_actuation == "native"
            else KINEMATIC_ACTUATOR_NAMES
        )
        self.native_actuator_ids = tuple(
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.native_actuator_names
        )
        expected_count = 5 if self.surface_actuation == "native" else 4
        if tuple(self.native_actuator_ids) != tuple(range(expected_count)):
            raise ValueError(
                f"{self.surface_actuation} actuators must occupy "
                f"ctrl[0:{expected_count}] in order: " + ", ".join(self.native_actuator_names)
            )

    def reset(
        self,
        position=(0.0, 0.0, MODEL_POSE[2]),
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        linear_velocity_world=(0.0, 0.0, 0.0),
        angular_velocity_body=(0.0, 0.0, 0.0),
    ) -> StepState:
        data = self.mjx.make_data(self.model)
        qpos = data.qpos
        qvel = data.qvel
        a = self.base_qpos_adr
        d = self.base_dof_adr
        qpos = qpos.at[a : a + 3].set(jnp.asarray(position, dtype=qpos.dtype))
        qpos = qpos.at[a + 3 : a + 7].set(jnp.asarray(quaternion_wxyz, dtype=qpos.dtype))
        qvel = qvel.at[d : d + 3].set(jnp.asarray(linear_velocity_world, dtype=qvel.dtype))
        # MuJoCo free-joint angular velocity is expressed in the local body frame.
        qvel = qvel.at[d + 3 : d + 6].set(jnp.asarray(angular_velocity_body, dtype=qvel.dtype))
        qpos = qpos.at[self.surface_qpos_adrs].set(jnp.zeros(6, dtype=qpos.dtype))
        qvel = qvel.at[self.surface_dof_adrs].set(jnp.zeros(6, dtype=qvel.dtype))
        qvel = qvel.at[self.rotor_dof_adr].set(0.0)
        data = data.replace(qpos=qpos, qvel=qvel)
        zero = jnp.asarray(0.0, dtype=qvel.dtype)
        return StepState(data, zero, zero)

    def reset_trimmed(self, trim, *, altitude_m: float = 30.0) -> StepState:
        """Initialize surface positions, actuator commands and motor state at trim."""
        quat = trim_quaternion_wxyz(trim)
        state = self.reset(
            position=(0.0, 0.0, float(altitude_m)),
            quaternion_wxyz=quat,
            linear_velocity_world=(float(trim.speed_m_s), 0.0, 0.0),
        )
        unified_ctrl = jnp.asarray(
            [trim.aileron_rad, trim.elevator_rad, trim.rudder_rad, trim.throttle],
            dtype=state.data.ctrl.dtype,
        )
        ctrl = (
            unified_ctrl_to_native_actuators(unified_ctrl)
            if self.surface_actuation == "native"
            else unified_ctrl
        )
        surfaces = jnp.asarray(trim_surface_deflections(trim), dtype=state.data.qpos.dtype)
        motor_ref = jnp.asarray(
            float(trim.throttle) * MOTOR.max_rot_velocity, dtype=state.data.qvel.dtype
        )
        rotor_velocity = MOTOR.turning_direction * motor_ref / MOTOR.rotor_velocity_slowdown_sim

        qpos = state.data.qpos.at[self.surface_qpos_adrs].set(surfaces)
        qpos = qpos.at[self.rotor_qpos_adr].set(jnp.asarray(0.0, dtype=qpos.dtype))
        qvel = state.data.qvel.at[self.surface_dof_adrs].set(
            jnp.zeros(6, dtype=state.data.qvel.dtype)
        )
        qvel = qvel.at[self.rotor_dof_adr].set(rotor_velocity)
        data = state.data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        return StepState(data, motor_ref, motor_ref)

    def set_ctrl(self, state: StepState, ctrl) -> StepState:
        """Write the four-channel Unified Aircraft API control vector.

        The public API is always [aileron,elevator,rudder,throttle].

        - kinematic reference model: data.ctrl has 4 entries.
        - native model: data.ctrl has 5 entries because left/right
          ailerons are independent MuJoCo actuators.
        """
        u = jnp.asarray(ctrl, dtype=state.data.ctrl.dtype)
        if u.shape != (4,):
            raise ValueError("ctrl must have shape (4,): [aileron,elevator,rudder,throttle]")
        lo = jnp.asarray((-0.53, -0.53, -0.53, 0.0), dtype=u.dtype)
        hi = jnp.asarray((0.53, 0.53, 0.53, 1.0), dtype=u.dtype)
        u = jnp.clip(u, lo, hi)

        internal_ctrl = (
            unified_ctrl_to_native_actuators(u) if self.surface_actuation == "native" else u
        )
        return StepState(
            state.data.replace(ctrl=internal_ctrl),
            state.motor_filter_state,
            state.motor_ref_current,
        )

    def get_ctrl(self, state: StepState):
        """Return the four-channel Unified Aircraft API control vector."""
        if self.surface_actuation == "native":
            return native_actuators_to_unified_ctrl(state.data.ctrl)
        return jnp.asarray(state.data.ctrl)

    def step_ctrl(
        self,
        state: StepState,
        *,
        armed=True,
        wind_world=(0.0, 0.0, 0.0),
        motor_failure_number=0,
        motor_load_scale=1.0,
        aero_drag_scale=1.0,
        dt=None,
    ) -> StepState:
        """Advance one step from the four-channel Unified Aircraft API command."""
        unified_ctrl = self.get_ctrl(state)
        return self.step(
            state,
            native_ctrl_to_px4_controls(unified_ctrl),
            armed=armed,
            wind_world=wind_world,
            motor_failure_number=motor_failure_number,
            motor_load_scale=motor_load_scale,
            aero_drag_scale=aero_drag_scale,
            dt=dt,
        )

    def step(
        self,
        state: StepState,
        actuator_controls,
        *,
        armed=True,
        wind_world=(0.0, 0.0, 0.0),
        motor_failure_number=0,
        motor_load_scale=1.0,
        aero_drag_scale=1.0,
        dt=None,
    ) -> StepState:
        """Advance one configured physical update, or a shorter remainder step."""
        step_dt = self.dt if dt is None else dt
        model = (
            self.model
            if dt is None
            else self.model.tree_replace({"opt.timestep": jnp.asarray(step_dt)})
        )
        data = state.data
        a = self.base_qpos_adr
        d = self.base_dof_adr
        quat = data.qpos[a + 3 : a + 7]
        R_bw = quat_wxyz_to_matrix(quat)
        R_wb = R_bw.T
        v_world = data.qvel[d : d + 3]
        omega_body = data.qvel[d + 3 : d + 6]
        v_body = R_wb @ v_world
        wind_body = R_wb @ jnp.asarray(wind_world, dtype=v_body.dtype)
        rotor_joint_velocity_current = data.qvel[self.rotor_dof_adr]
        rotor_joint_position_current = data.qpos[self.rotor_qpos_adr]

        # LiftDragPlugin callbacks read the joint positions already present at
        # WorldUpdateBegin. The motor plugin likewise uses the current motor
        # reference and rotor joint speed.
        current_deflections = data.qpos[self.surface_qpos_adrs]
        loads = compute_plugin_loads(
            v_body=v_body,
            omega_body=omega_body,
            wind_body=wind_body,
            surface_deflections_current=current_deflections,
            motor_filter_state=state.motor_filter_state,
            rotor_joint_velocity_current=rotor_joint_velocity_current,
            rotor_joint_position_current=rotor_joint_position_current,
            motor_ref_current=state.motor_ref_current,
            dt=step_dt,
            motor_failure_number=motor_failure_number,
            motor_load_scale=motor_load_scale,
            aero_drag_scale=aero_drag_scale,
        )

        # The GazeboMavlinkInterface callback is registered after the six
        # LiftDrag plugins and motor plugin in plane.sdf.jinja. It writes the
        # newly received actuator references after those loads were computed.
        cmd_next = map_px4_controls(actuator_controls, armed=armed)
        lo, hi = JOINT_LIMIT
        surface_targets_next = jnp.clip(cmd_next.deflections(), lo, hi)
        surface_rates_next = gazebo_position_kinematic_joint_rates(omega_body)
        qpos, qvel = apply_surface_actuation_mode(
            data.qpos,
            data.qvel,
            self.surface_qpos_adrs,
            self.surface_dof_adrs,
            surface_targets_next,
            surface_rates_next,
            self.surface_actuation,
        )

        # GazeboMotorModel ends UpdateForcesAndMoments with Joint::SetVelocity.
        qvel = qvel.at[self.rotor_dof_adr].set(loads.rotor_joint_velocity_next)

        xfrc = jnp.zeros_like(data.xfrc_applied)
        base_force_world = R_bw @ loads.base_force_body
        base_torque_world = R_bw @ loads.base_torque_body
        rotor_force_world = R_bw @ loads.rotor_force_body
        xfrc = xfrc.at[self.base_body_id, :3].set(base_force_world)
        xfrc = xfrc.at[self.base_body_id, 3:].set(base_torque_world)
        # The rotor hinge transmits thrust and drag to the airframe.
        xfrc = xfrc.at[self.rotor_body_id, :3].set(rotor_force_world)

        data = data.replace(qpos=qpos, qvel=qvel, xfrc_applied=xfrc)
        if self.aero_integration == "linear_implicit":
            if __package__ and "." in __package__:
                from ..dynamics.implicit_aero import step_linear_implicit
            else:
                from dynamics.implicit_aero import step_linear_implicit
            data = step_linear_implicit(
                self, model, data, R_bw, current_deflections, wind_body, aero_drag_scale
            )
        else:
            data = self.mjx.step(model, data)
        return StepState(data, loads.motor_filter_state_next, cmd_next.motor_ref)
