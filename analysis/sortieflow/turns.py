"""Fixed-task execution curves from matched formal trajectories on scene 4180."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .experiment_paths import HERE, OUTPUT
from .methods import METHODS, PROPOSED_METHOD
from analysis.four_experiments.reference import reference, geo

ROOT = HERE.parents[1]
CASE = OUTPUT / "fixed_4180"
FORMAL = HERE / "experiments"
METHODS = dict(METHODS, FM=PROPOSED_METHOD)
COLORS = dict(FM="#b33226", JITEP="#395e91", SFC="#b17028", Spline="#8d5682")


def clearance(p, boxes):
    nearest = np.full(len(p), np.inf)
    for center, half in boxes:
        gap = abs(p - center) - half - 3
        sdf = np.linalg.norm(np.maximum(gap, 0), axis=1) + np.minimum(gap.max(axis=1), 0)
        nearest = np.minimum(nearest, sdf)
    return nearest


def main():
    CASE.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(FORMAL / "fixed_4180/outcomes.csv").query("map == 4180")
    assert len(data) == len(METHODS) and data.plan_complete.all()
    task = json.loads(
        (ROOT / "analysis/four_experiments/data/paired_maps/city54/maps/4180.json").read_bytes()
    )
    boxes = [
        (np.array([o[k + "_m"] for k in "xyz"]), np.array([o["s" + k + "_m"] for k in "xyz"]) / 2)
        for o in task["scene"]["obstacles"]
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 5.35), sharex=True, sharey=True, layout="constrained"
    )
    margin_fig, margin_ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    records = []
    for row, ax in zip(data.itertuples(), axes.flat):
        m = "JITEP" if row.method == "SAS*+JITEP" else row.method
        color = COLORS[m]
        folder = FORMAL / "timing" / m / "4180"
        spline = (
            json.loads((folder / "benchmark/results.json").read_bytes())["rows"][0]
            if m == "Spline"
            else None
        )
        refs = reference(
            ROOT / row.reference_path,
            m,
            np.array(task["goal_enu"]),
            np.array(task["start_enu"]),
            spline,
        )
        with np.load(ROOT / row.trace_path) as z:
            actual = geo.raw(z, "", 0.004)
        ticks = actual.ticks()
        gate = geo.gates(ticks, np.array(task["goal_enu"]), np.array(task["start_enu"]))
        tracking = geo.tracking(ticks, refs, gate["goal_tick"])["tracking_max_m"]
        np.testing.assert_allclose(tracking, row.tracking_max_m, atol=1e-10)
        margin = clearance(actual.p, boxes)
        # Refine the closest point between neighbouring 4 ms samples.
        from scipy.optimize import minimize_scalar

        near = int(margin.argmin())
        candidates = np.where(np.minimum(margin[:-1], margin[1:]) < margin[near] + 0.08)[0]
        best = (float(margin[near]), float(near))
        for j in candidates:
            start = actual.p[j]
            step = actual.p[j + 1] - start
            for c, h in boxes:
                if np.max(abs(start - c) - h - 3) > margin[near] + 0.09:
                    continue

                def signed(f):
                    gap = abs(start + f * step - c) - h - 3
                    return np.linalg.norm(np.maximum(gap, 0)) + min(0, gap.max())

                r = minimize_scalar(
                    signed, bounds=(0, 1), method="bounded", options={"xatol": 1e-10}
                )
                if r.fun < best[0]:
                    best = (float(r.fun), j + r.x)
        depth, index = best
        exact = np.array([np.interp(index, np.arange(len(actual.p)), col) for col in actual.p.T])
        dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(actual.p, axis=0), axis=1))]
        arc = np.interp(index, np.arange(len(dist)), dist)
        insert = int(np.ceil(index))
        margin_ax.plot(
            np.insert(dist, insert, arc),
            np.insert(margin, insert, depth),
            color=color,
            label=METHODS[m],
            lw=1.45 if m == "FM" else 1.0,
            zorder=5 if m == "FM" else 2,
        )
        pd.DataFrame(
            {"t_s": actual.t, "arc_m": dist, "margin_m": margin, "bank_deg": actual.bank}
        ).to_csv(CASE / f"margin_{m}.csv", index=False)
        for c, h in boxes:
            ax.add_patch(
                Rectangle(
                    c[:2] - h[:2] - 3,
                    *(2 * h[:2] + 6),
                    fill=False,
                    edgecolor="#a7aeb4",
                    lw=0.45,
                    ls="--",
                )
            )
            ax.add_patch(
                Rectangle(c[:2] - h[:2], *(2 * h[:2]), facecolor="#d5d9dd", edgecolor="none")
            )
        for ref in refs.values():
            ax.plot(*ref.p[:, :2].T, color="#24292c", ls="--", lw=1.3, zorder=3)
        ax.plot(*actual.p[:, :2].T, color=color, lw=0.9, zorder=4)
        ax.scatter(
            *exact[:2],
            facecolors="none",
            edgecolors="white",
            marker="o",
            s=72,
            linewidths=3.6,
            zorder=5,
        )
        ax.scatter(
            *exact[:2],
            facecolors="none",
            edgecolors=color,
            marker="o",
            s=72,
            linewidths=1.8,
            zorder=6,
        )
        ax.set(
            aspect="equal",
            title=dict(METHODS, SFC="SFC-SCP", Spline="A-B-spline")[m],
            xlabel="East (m)" if ax.get_subplotspec().is_last_row() else "",
            ylabel="North (m)" if ax.get_subplotspec().is_first_col() else "",
        )
        if m == "FM":
            assert row.replay_and_six_checks

        records.append(
            dict(
                method=METHODS[m],
                min_obstacle_margin_m=depth,
                closest_time_s=index * 0.004,
                closest_arclength_m=arc,
                max_tracking_error_m=tracking,
                feasible=row.replay_and_six_checks,
            )
        )
    fig.legend(
        handles=[
            plt.Line2D([], [], ls="--", color="#24292c", label="Plan"),
            plt.Line2D([], [], color="gray", label="Flight"),
            plt.Line2D(
                [],
                [],
                ls="none",
                marker="o",
                markerfacecolor="none",
                markeredgewidth=1.6,
                markersize=8,
                color="#343c43",
                label="Closest approach",
            ),
        ],
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(CASE / "flight_top_view.pdf")
    margin_ax.axhline(0, ls="--", color="#282828", lw=0.9)
    margin_ax.set(xlabel="Distance flown (m)", ylabel="Obstacle safety margin (m)")
    margin_ax.legend(
        ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False
    )
    margin_fig.savefig(CASE / "flight_obstacle_margin.pdf")
    pd.DataFrame(records).to_csv(CASE / "flight_metrics.csv", index=False)


if __name__ == "__main__":
    main()
