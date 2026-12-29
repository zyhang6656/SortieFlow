"""Plot planning rates, flight comparisons and obstacle margins."""

from .common import *
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch


def rates():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.92), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.976, bottom=0.23, top=0.71, wspace=0.14)
    for ax, n in zip(axes, [54, 72]):
        rows = pd.read_csv(TD / f"city{n}.csv").replace(DISPLAY_NAMES)
        for j, (m, r) in enumerate(zip(METHODS, rows.itertuples())):
            assert r.method == METHODS[m]
            a, b = r.feasible_pct, r.planned_pct
            c = COLORS[m]
            ax.plot([a, b], [j, j], color=c, lw=1.1)
            ax.scatter(b, j, s=54, edgecolors=c, facecolors="white", zorder=3)
            ax.scatter(a, j, s=17, c=c, zorder=4)
        ax.set(
            ylim=(3.45, -0.45),
            xlim=(-4, 104),
            yticks=range(4),
            yticklabels=METHODS.values(),
            xlabel="Rate (%)",
            xticks=range(0, 101, 20),
        )
        ax.set_title(f"{n} buildings", fontsize=10, pad=2)
        ax.grid(axis="x", lw=0.35)
        ax.tick_params(axis="y", length=0)
    fig.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=6, markerfacecolor=f, color="k", label=l)
            for f, l in [("white", "Planning success"), ("black", "Flight feasibility")]
        ],
        ncol=2,
        loc="upper center",
        borderaxespad=0,
    )
    save(fig, "rates")


def pair():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.88))
    fig.subplots_adjust(left=0.074, right=0.988, top=0.855, bottom=0.268, wspace=0.208)
    for ax in axes:
        ax.grid(lw=0.35, color="#d5d9df")
        ax.tick_params(labelsize=9)
    return fig, *axes


def labels(axes, titles):
    for ax, title in zip(axes, titles):
        ax.text(0.5, -0.325, title, ha="center", va="top", transform=ax.transAxes)


def margin():
    fig, a, b = pair()
    metrics = pd.read_csv(TD / "flight_metrics.csv").replace(DISPLAY_NAMES).set_index("method")
    for m, name in METHODS.items():
        raw = pd.read_csv(TD / f"margin_{m}.csv")
        rec = metrics.loc[name]
        center = rec.closest_arclength_m
        i = raw.arc_m.searchsorted(center)
        x = np.insert(raw.arc_m.values, i, center)
        y = np.insert(raw.margin_m.values, i, rec.min_obstacle_margin_m)
        for ax, u in [(a, x), (b, x - center)]:
            ax.plot(u, y, color=COLORS[m], label=name, lw=1.1)
        b.scatter(0, rec.min_obstacle_margin_m, s=10, c=COLORS[m], zorder=6)
    a.set(xlim=(0, a.dataLim.xmax), xlabel="Distance flown (m)")
    b.set(xlim=(-25, 25), xlabel="Distance from closest approach (m)")
    b.relim()
    b.set_ylim(
        -0.35, max(line.get_ydata()[abs(line.get_xdata()) <= 25].max() for line in b.lines) * 1.08
    )
    for ax in [a, b]:
        ax.axhline(0, ls="--", lw=0.7, c="k")
        ax.set_ylabel("Safety margin (m)")
    labels([a, b], ["(a) Entire flight", "(b) Closest approach"])
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4)
    save(fig, "flight_obstacle_margin")


def moving():
    fig, a, b = pair()
    old = pd.read_csv(DYNAMIC / "figure_9a.csv")
    now = pd.read_csv(DYNAMIC / "dynamic_flight.csv")
    now = now[
        now.time_s <= json.loads((DYNAMIC / "dynamic.json").read_bytes())["metrics"]["goal_s"]
    ]
    gap = pd.read_csv(DYNAMIC / "figure_9b.csv")
    events = pd.read_csv(DYNAMIC / "events.csv")
    blue = "#1556a8"
    a.plot(old.east_m, old.north_m, "--", color="#c46000", label="Original trajectory")
    a.plot(now.east_m, now.north_m, color=blue, label="Replanned trajectory")
    # Project the same obstacle footprints as in the 3-D flight view.
    from analysis.local_replanning.locked_scenes import World

    world = World("dynamic")
    for x, y, _, hx, hy, _ in world.base[~world.dynamic]:
        a.add_patch(
            Rectangle(
                (x - hx, y - hy), 2 * hx, 2 * hy, fc="#dce2e7", ec="#929eaa", lw=0.45, zorder=1.6
            )
        )
    for i in (0, -1):
        r = old.iloc[i]
        boxes = world.at(r.time_s)[world.dynamic]
        assert np.any(
            np.all(np.isclose(boxes[:, :2], [r.obstacle_east_m, r.obstacle_north_m]), axis=1)
        )
        for x, y, _, hx, hy, _ in boxes:
            a.add_patch(
                Rectangle(
                    (x - hx, y - hy),
                    2 * hx,
                    2 * hy,
                    ec="#b3164d",
                    fc="none" if i == 0 else "#edc4d1",
                    ls="--" if i == 0 else "-",
                    zorder=1.8,
                )
            )
            a.text(
                x + hx + 2,
                y + (6 if i and x < 0 else 0),
                f"{r.time_s:.0f} s",
                va="center",
                clip_on=True,
            )
    v = json.loads((DYNAMIC / "mesh_contact.json").read_bytes())["evidence"]["base_link_visual"][
        "vertex_world"
    ][:2]
    a.scatter(*v, facecolor="white", edgecolor="#b3164d", zorder=5, s=20)
    a.annotate("Collision", v, (-27, 12), arrowprops={"arrowstyle": "->", "color": "#77243d"})
    # Keep both panels the same size and use equal distances per metre.
    y0, y1 = -94, 44
    xc = -22
    w, h = a.get_window_extent().size
    dx = (y1 - y0) * w / h
    a.set(
        xlim=(xc - dx / 2, xc + dx / 2),
        ylim=(y0, y1),
        xlabel="East (m)",
        ylabel="North (m)",
        xticks=range(-150, 101, 50),
        yticks=range(-80, 41, 20),
    )
    a.set_aspect("equal", adjustable="box")
    a.apply_aspect()
    for r in events.itertuples():
        b.axvspan(r.trigger_s, r.actual_switch_s, color="#d7c5e9", alpha=0.8)
    (line,) = b.plot(gap.time_s, gap.clearance_m, color=blue, lw=1.05, label="Clearance")
    limit = b.axhline(3, lw=1, c="#b3164d", ls="--", label="3 m limit")
    i = gap.clearance_m.idxmin()
    b.annotate(
        f"{gap.clearance_m[i]:.3f} m",
        (gap.time_s[i], gap.clearance_m[i]),
        (48, 32),
        arrowprops={"arrowstyle": "->"},
    )
    b.set(
        xlim=(0, gap.time_s.max()), ylim=(0, 42), xlabel="Flight time (s)", ylabel="Clearance (m)"
    )
    for ax, handles in [
        (a, a.lines),
        (b, [Patch(color="#d7c5e9", label="Trigger to switch"), line, limit]),
    ]:
        ax.legend(
            handles=handles,
            ncol=len(handles),
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            fontsize=9,
            columnspacing=0.8,
            handlelength=1.6,
            handletextpad=0.35,
        )
    labels([a, b], ["(a) Flight paths", "(b) Minimum clearance"])
    np.testing.assert_allclose(a.get_window_extent().size, b.get_window_extent().size)
    save(fig, "figure_9")


if __name__ == "__main__":
    rates()
    margin()
    moving()
