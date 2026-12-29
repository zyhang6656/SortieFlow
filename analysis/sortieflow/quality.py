"""Fixed-task metrics and six-point dynamic residuals."""

import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline, CubicHermiteSpline
from .methods import METHODS, PROPOSED_METHOD
from .experiment_paths import HERE, OUTPUT
from analysis.four_experiments.reference import reference

ROOT = HERE.parents[1]
FORMAL = HERE / "experiments/quality_run"
CASE = OUTPUT / "fixed_4241"
METHODS = dict(METHODS, FM=PROPOSED_METHOD)
from algorithms.sfc_scp.dynamics import rates
from algorithms.a_b_spline.optimizer import flatness
from analysis.four_experiments.quality import (
    coordinated_rates,
    solve_leg,
    COMPONENTS,
)


def optimizer_metrics(method, plan, air, fractions):
    if method == "SFC":
        t, x = plan["time"], plan["nodes"]
        interpolator = CubicHermiteSpline(t, x[:, :6], rates(x))

        def load(ti):
            return np.stack([np.interp(ti, t, c) for c in x[:, 6:].T], axis=-1)

        def rhs(ti, state, *_):
            return rates(np.r_[state, load(ti)][None])[0]

        ti = t[0] + fractions * (t[-1] - t[0])
        res = interpolator(ti, 1) - rates(np.column_stack([interpolator(ti), load(ti)]))
        end = solve_leg(t, x[0, :6], rhs)[-1]
        return np.linalg.norm(end[:3] - x[-1, :3]), ti, res
    segments = [
        BSpline(plan[f"{leg}_knots_s"], plan[f"{leg}_refined_control_points"], 3)
        for leg in ("outbound", "inbound")
    ]
    ends = np.cumsum([s.t[-1] for s in segments])
    ti = fractions * ends[-1]
    residual = []
    state = None
    for curve, offset, end in zip(segments, [0, ends[0]], ends):

        def ref(t):
            s, n = flatness(curve(t), curve(t, 1), curve(t, 2), air)
            return s, n * air.mass * air.gravity

        def rhs(t, x, *_):
            s, lift = ref(np.array([t]))
            return coordinated_rates(x[None, :], s[:, 7], s[:, 8], lift, air)[0]

        if state is None:
            state = ref(np.array([0.0]))[0][0, :6]
        state = solve_leg(np.unique(curve.t), state, rhs)[-1]
        times = ti[(ti >= offset) & (ti < end)] - offset
        s, lift = ref(times)
        v, a = curve(times, 1), curve(times, 2)
        h = np.linalg.norm(v[:, :2], axis=1)
        speed = s[:, 3]
        deriv = np.column_stack(
            [
                v,
                (v * a).sum(1) / speed,
                (v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / h**2,
                (h * a[:, 2] - v[:, 2] * (v[:, :2] * a[:, :2]).sum(1) / h) / speed**2,
            ]
        )
        residual.extend(deriv - coordinated_rates(s[:, :6], s[:, 7], s[:, 8], lift, air))
    return np.linalg.norm(state[:3] - segments[-1](segments[-1].t[-1])), ti, np.array(residual)


def main():
    CASE.mkdir(parents=True, exist_ok=True)
    fractions = np.sort(np.random.default_rng(42).uniform(size=6))
    task = json.loads(
        (ROOT / "analysis/four_experiments/data/paired_maps/city54/maps/4241.json").read_bytes()
    )
    goal, home = np.array(task["goal_enu"]), np.array(task["start_enu"])
    quality, residual = [], []
    for row in pd.read_csv(FORMAL / "reconcile/outcomes.csv").query("map==4241").itertuples():
        m = "JITEP" if row.method == "SAS*+JITEP" else row.method
        timer = json.loads((ROOT / row.plan_provenance).read_bytes())
        flight = CASE / f"{m}_flight.npz"
        replay = np.load(
            flight if flight.exists() else HERE / "experiments/fixed_4241" / flight.name
        )
        spline = (
            json.loads((FORMAL / "timing/Spline/4241/benchmark/results.json").read_bytes())["rows"][
                0
            ]
            if m == "Spline"
            else None
        )
        refs = reference(ROOT / row.reference_path, m, goal, home, spline)
        duration = sum(r.t[-1] for r in refs.values())
        if m in ("FM", "JITEP"):
            err, times, res = replay["endpoint_m"], replay["sample_s"], replay["residual"]
        else:
            with np.load(ROOT / row.reference_path) as z:
                err, times, res = optimizer_metrics(
                    m, z, SimpleNamespace(**spline["aircraft"]) if spline else None, fractions
                )
        assert res.shape == (6, 6) and np.isfinite(res).all() and np.isfinite(err)
        for f, t, r in zip(fractions, times, res):
            residual.append(
                dict(
                    method=METHODS[m],
                    requested_relative_time=f,
                    sampled_time_s=t,
                    **dict(zip(COMPONENTS, r)),
                )
            )
        quality.append(
            dict(
                method=METHODS[m],
                planned_duration_s=duration,
                flight_to_home_s=row.flight_to_home_s,
                planning_s=timer["wall_s"],
                integration_endpoint_m=float(err),
                **dict(zip(COMPONENTS, abs(res).max(axis=0))),
            )
        )
    pd.DataFrame(quality).to_csv(CASE / "fixed_quality.csv", index=False)
    pd.DataFrame(residual).to_csv(CASE / "six_sample_residuals.csv", index=False)


if __name__ == "__main__":
    main()
