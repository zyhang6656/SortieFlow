"""100 ms command interface with 25 closed-loop Schur updates."""
import jax
import jax.numpy as jnp
from control.high_level import AnalyticControllerGains
from dynamics.schur_100ms import make_transition, H, S, STEPS_PER_COMMAND, V


class Aircraft100ms:
    """Free-flight dynamics for physical roll, flight-path and airspeed commands.

    Each command advances one 100 ms step. The roll and flight-path angles
    are in radians, and airspeed is in metres per second.
    """

    physics_dt_s = H
    physics_steps_per_command = STEPS_PER_COMMAND
    dt_s = physics_dt_s * physics_steps_per_command
    state_size = 29

    @classmethod
    def from_env(cls, env):
        """Use the same trim, controller and airframe for training and planning."""
        return cls(env.schedule, gains=env.gains, xml_path=env.plant.xml_path)

    def __init__(self, schedule, *, gains=AnalyticControllerGains(), xml_path=None):
        unpack, tick = make_transition(schedule, gains, xml_path)
        # Training differentiates this same configured transition one tick at a time.
        self.unpack, self.tick = unpack, tick

        def one(x, commands):
            path = jax.lax.scan(tick, unpack(x), commands)[1]
            return jnp.concatenate([x[None], path])

        self._rollout = jax.jit(jax.vmap(one))

    @staticmethod
    def complete(x):
        """Append phase, shaft speed, common aileron, flaps and six rates once."""
        x = jnp.asarray(x)
        if x.shape[-1] == 29:
            return x
        if x.shape[-1] != 18:
            raise ValueError("expected 18 legacy or 29 full state channels")
        extra = jnp.zeros((*x.shape[:-1],11),dtype=x.dtype).at[...,1].set(x[...,16]*S)
        return jnp.concatenate([x,extra],-1)

    @staticmethod
    def from_native(state):
        ps = state.plant_state
        p,v = ps.data.qpos,ps.data.qvel
        return jnp.concatenate([p[:7],v[:6],jnp.stack([(p[9]-p[8])/2,p[12],p[13],
            ps.motor_filter_state/V,ps.motor_ref_current/V,p[7],v[6],(p[8]+p[9])/2,p[10],p[11]]),v[7:13]])

    @staticmethod
    def pack_state(position_enu, quaternion_flu_enu, velocity_enu, angular_velocity_flu,
                   surfaces_rad, motor_fraction, throttle_command):
        """Pack ENU position/velocity, scalar-first quaternion, FLU rates and actuators.

        Surfaces are ordered aileron, elevator, rudder. Both propulsion
        values are fractions of maximum motor speed.
        """
        airframe = map(jnp.asarray, (position_enu, quaternion_flu_enu, velocity_enu, angular_velocity_flu, surfaces_rad))
        return Aircraft100ms.complete(jnp.concatenate((*airframe, jnp.asarray(motor_fraction)[..., None],
                                jnp.asarray(throttle_command)[..., None]), axis=-1))

    def step(self, state, command):
        """Advance one state or one batch of states by 100 ms."""
        return self.rollout(state, jnp.asarray(command)[..., None, :])[..., -1, :]

    def rollout(self, initial, commands):
        """Return initial and subsequent states for one sequence or a batch."""
        initial = self.complete(initial)
        commands = jnp.asarray(commands,dtype=initial.dtype)
        if (initial.ndim not in (1, 2) or initial.shape[-1] != self.state_size or
                commands.ndim != initial.ndim + 1 or commands.shape[-1] != 3 or
                commands.shape[:-2] != initial.shape[:-1]):
            raise ValueError('expected [29] with [T, 3], or [B, 29] with [B, T, 3]')
        if initial.ndim == 1:
            return self._rollout(initial[None], commands[None])[0]
        return self._rollout(initial, commands)
