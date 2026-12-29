"""JITEP waypoint extensions with native 4 ms MJX prediction and flight validation."""

from functools import partial
import math
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from algorithms.common.search.sas import SASSettings
from algorithms.common.search.roundtrip import Node
from .search import joint_search
from algorithms.common.tracking.waypoint import JITEP_LOOKAHEAD_M
from algorithms.sas_jitep.primitives import finish_at_home, sas_waypoints
from algorithms.common.rollout.waypoint_rollout import COMMANDS, _native_waypoint_kernel

NATIVE_BATCH_SIZE = 3


class NativeJITEPPlanner:
    """Search with command-boundary states and retain the chosen SAS targets."""

    def __init__(self, native, *, rolling_lookahead_m=JITEP_LOOKAHEAD_M):
        if rolling_lookahead_m is not None and not (
            math.isfinite(rolling_lookahead_m) and rolling_lookahead_m > 0
        ):
            raise ValueError("Rolling lookahead must be a positive finite distance")
        if not (
            math.isclose(native.dt, 0.004, rel_tol=0.0, abs_tol=1e-12)
            and math.isclose(native.period, 0.1, rel_tol=0.0, abs_tol=1e-12)
            and native.env.physics_steps == 25
        ):
            raise ValueError("JITEP requires 0.004 s native physics at 0.1 s command boundaries")
        from env.fixedwing_env import FixedWingMJXFidelity

        env = native.env
        if (
            not env.composed
            or type(env.plant) is not FixedWingMJXFidelity
            or env.plant.aero_integration != "explicit"
            or not math.isclose(env.plant.mj_model.opt.timestep, 0.004, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("JITEP requires the original explicit 0.004 s MJX plant")
        self.engine = native
        self.lookahead = rolling_lookahead_m
        self._simulate = _native_waypoint_kernel(native, rolling_lookahead_m=self.lookahead)
        self._dynamics_s = 0.0

    def warmup(self, initial, goal):
        initial_feature = self.engine.features(initial)
        root = Node(initial, initial_feature, None, [], False, 0.0)
        self.predict(root, [goal], goal)

    def predict(self, node, points, aim, *, deadline=None):
        results = []
        for first in range(0, len(points), NATIVE_BATCH_SIZE):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            results.extend(
                self._predict_batch(node, points[first : first + NATIVE_BATCH_SIZE], aim)
            )
        return results

    def _predict_batch(self, node, points, aim):
        from algorithms.common.constraints.batch_validation import prefix_reasons

        padded = np.array([*points, *([points[-1]] * (NATIVE_BATCH_SIZE - len(points)))])
        started = time.perf_counter()
        arrival, traces, controls = jax.device_get(self._simulate(node.state, padded, aim))
        self._dynamics_s += time.perf_counter() - started
        previous_speed = 15.0 if node.edges else float(node.feature[3])
        last, reasons = prefix_reasons(
            traces,
            controls[: len(points)],
            np.asarray(points),
            np.tile(aim, (len(points), 1)),
            np.full(len(points), previous_speed),
            self.engine,
        )
        results = []
        for lane, (index, reason) in enumerate(zip(last, reasons, strict=True)):
            if reason:
                results.append(dict(valid=False, reason=reason))
                continue
            count = int(index) + 1
            trace = {
                key: np.concatenate(
                    (data[lane, 0], data[lane, 1:count, 1:].reshape((-1,) + data.shape[3:]))
                )
                for key, data in traces.items()
            }
            state = jax.tree.map(lambda val: jnp.asarray(val[lane]), arrival)
            edge = dict(
                waypoint=np.array(points[lane]),
                trace=trace,
                controls=controls[lane, :count].copy(),
                ticks=count,
                valid=True,
                failures=(),
                full_controls=True,
            )
            results.append(dict(valid=True, state=state, edges=[edge]))
        return results

    def search(self, initial, goal, seconds, *, progress=None):
        self._dynamics_s = 0.0

        def shooter(engine, node, aim, deadline):
            results = iter(())

            def prepare(points):
                nonlocal results
                results = iter(self.predict(node, points, aim, deadline=deadline))

            def connect(point):
                if time.perf_counter() >= deadline:
                    return dict(valid=False, reason="wall_time_limit")
                return next(results)

            return SimpleNamespace(prepare=prepare, connect=connect)

        def finish(engine, initial, arrival, edges, split):
            result = finish_at_home(engine, initial, edges, split)
            if result is not None:
                result.update(
                    waypoints_enu=np.stack([e["waypoint"] for e in edges]),
                    waypoint_split=split,
                    lookahead_m=self.lookahead or 0.0,
                    max_segment_commands=COMMANDS,
                )
            return result

        candidates = partial(sas_waypoints, self.engine, SASSettings())
        result = joint_search(
            self.engine,
            initial,
            goal,
            seconds=seconds,
            max_length_m=3000.0,
            shooter_factory=shooter,
            waypoint_candidates=candidates,
            finish_route=finish,
            progress=progress,
        )
        return dict(
            result,
            planning_dt_s=0.004,
            execution="ordered_waypoints",
            candidate_dynamics_s=self._dynamics_s,
        )
