"""Replay stored controls to recover body poses and continuous mission endpoint errors."""

import json
from .quality import ROOT, CASE, FORMAL
from analysis.four_experiments import replay as fine
from algorithms.common.data.environment import configure_planning_environment

configure_planning_environment()
import jax
import numpy as np
import pandas as pd
from algorithms.common.data.map_data import MapData
from training.commands import decode_commands


def main():
    CASE.mkdir(exist_ok=True, parents=True)
    DEFAULT_MAP_ROOT = ROOT / "analysis/four_experiments/data/paired_maps/city54"
    entry = next(
        e
        for e in json.loads((DEFAULT_MAP_ROOT / "manifest.json").read_bytes())
        if e["seed"] == 4241
    )
    world = MapData(DEFAULT_MAP_ROOT, entry)
    fractions = np.sort(np.random.default_rng(42).uniform(size=6))
    env = world.engine.env
    advance_one = one_step(env)
    for row in pd.read_csv(FORMAL / "reconcile/outcomes.csv").query("map==4241").itertuples():
        m = "JITEP" if row.method == "SAS*+JITEP" else row.method
        folder = CASE / f"{m}_flight.npz"
        if folder.exists():
            continue
        print(m, flush=True)
        with np.load(ROOT / row.trace_path) as z:
            pos = z["positions_enu"]
            u = z["controls"] if "controls" in z else np.load(ROOT / row.reference_path)["controls"]
        cmd = np.asarray(decode_commands(u, env.config["commands"]))

        @jax.jit
        def poses(state, command):
            def sub(st, _):
                st = env._physics_step(st, command)
                return st, jax.numpy.concatenate(
                    [st.plant_state.data.qpos, st.plant_state.data.qvel[:3]]
                )

            return jax.lax.scan(sub, state, None, length=25)

        state = world.initial
        samples = [np.r_[state.plant_state.data.qpos, state.plant_state.data.qvel[:3]][None]]
        for command in cmd:
            state, sub = poses(state, command)
            samples.append(np.asarray(sub))
        qpos = np.concatenate(samples)
        err = np.linalg.norm(qpos[:, :3] - pos, axis=1).max()
        if err > 0.01:
            raise ValueError((m, "saved flight mismatch", err))
        values = dict(qpos=qpos[:, :14], vel=qpos[:, 14:], replay_max_delta_m=err, controls=u)
        if m in ("FM", "JITEP"):
            with np.load(ROOT / row.reference_path) as z:
                pc = np.asarray(decode_commands(z["controls"], env.config["commands"]))
                planned = z["trajectory_positions_enu"]
                if m == "JITEP":
                    np.testing.assert_allclose(np.diff(z["trajectory_time_s"]), 0.004, atol=1e-9)
                    planned = planned[::25]
                assert len(planned) == len(pc) + 1
            initial, nominal, refined, position = fine.sas_steps(world)
            _, points = fine.replay_leg(initial, refined, position, pc)
            values["endpoint_m"] = np.linalg.norm(points[-1] - planned[-1])
            # Compare the recorded trajectory slope inside a single held-command
            # interval to the local velocity and acceleration of the flight law.
            st = initial
            picks = np.floor(fractions * len(pc)).astype(int)
            residual = []
            for i, c in enumerate(pc):
                if i in picks:
                    v = np.asarray(st.plant_state.data.qvel[:3])
                    dt = 0.1
                    after = advance_one(st, c)
                    a = (np.asarray(after.plant_state.data.qvel[:3]) - v) / 0.004
                    dp = (planned[i + 1] - planned[i]) / dt
                    vnext = np.asarray(nominal(st, c).plant_state.data.qvel[:3])
                    vmag = np.linalg.norm(v)
                    h = np.hypot(*v[:2])
                    speed_dot = v @ a / vmag
                    yaw_dot = (v[0] * a[1] - v[1] * a[0]) / h**2
                    gamma_dot = (h * a[2] - v[2] * (v[:2] @ a[:2]) / h) / vmag**2

                    def angles(w):
                        return np.array(
                            [
                                np.linalg.norm(w),
                                np.arctan2(w[1], w[0]),
                                np.arctan2(w[2], np.hypot(*w[:2])),
                            ]
                        )

                    delta = angles(vnext) - angles(v)
                    delta[1] = np.arctan2(np.sin(delta[1]), np.cos(delta[1]))
                    residual.append(np.r_[dp - v, delta / dt - [speed_dot, yaw_dot, gamma_dot]])
                st = nominal(st, c)
            if np.linalg.norm(np.asarray(position(st)) - planned[-1]) > 0.01:
                raise ValueError(f"{m} nominal endpoint mismatch")
            values.update(sample_s=picks * 0.1, residual=np.array(residual))
        np.savez_compressed(folder, **values)


def one_step(env):
    return jax.jit(env._physics_step)


if __name__ == "__main__":
    main()
