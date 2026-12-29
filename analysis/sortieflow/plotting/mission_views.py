"""Figures 8 and 9. Render both missions at the same physical scale."""

from .common import *
from analysis.local_replanning.plot_experiments_56 import (
    World,
    MAP_SHA256,
    MOTION_SHA256,
    GOAL,
    overview,
    chase,
    mark_motion,
    make_model,
    mj,
    SIDE,
    LOCAL,
    WIDTH,
    GAP,
    ACT,
    RET,
    OLD,
    NEW,
    MOT,
    Line2D,
)


def render(kind, *, times=None, focus=None):
    w = World(kind)
    folder = DYNAMIC if kind == "dynamic" else DATA / "static"
    log = json.loads((folder / (kind + ".json")).read_bytes())
    assert log["map_sha256"] == MAP_SHA256
    dyn = kind == "dynamic"
    q = np.load(folder / (kind + ".npz"))["qpos"]
    end = (len(q) - 1) // 25
    nom = np.load(folder / ("dynamic_start.npz" if dyn else "static_nominal.npz"))
    turn = int(nom["split"])
    plan = nom["path"]
    if dyn:
        assert log["motion_sha256"] == MOTION_SHA256
        e = log["events"][0]
        turn = int(log["metrics"]["goal_tick"])
        groups = [(q[: turn * 25 + 1 : 25, :3], ACT, False), (q[turn * 25 :: 25, :3], RET, False)]
        trigger = round(e["trigger_s"] * 10)
        switch = round(e["actual_switch_s"] * 10)
        times = [96, 171, 220]
        titles = ["Complete round trip", "Before the alert", "Diverging routes", "Obstacle cleared"]
        focus = [55]
        initial_out = plan[: int(nom["split"]) + 1]
        with np.load(folder / "staged_flight/candidate_001.npz") as segment:
            candidate = segment["path"][: int(segment["split"]) + 1]
        assert max(times) < turn and all(
            np.linalg.norm(p[-1] - GOAL) <= 2 for p in (initial_out, candidate)
        )
    else:
        groups = [(q[: turn * 25 + 1 : 25, :3], ACT, False), (q[turn * 25 :: 25, :3], RET, False)]
        assert times is not None and focus is not None
        titles = ["Complete round trip", "Approach", "Closest passage", "After the turn"]

    img, marks = overview(w, end * 0.1, groups)
    # Reserve the same space for both overview cameras.
    H = 1516
    assert H >= img.shape[0]
    images = [(img, marks)]
    model = make_model()
    model.vis.global_.fovy = 76.0
    model.vis.map.znear = 0.0001
    with mj.Renderer(model, LOCAL, SIDE, max_geom=14000) as r:
        for i, t in enumerate(times):
            if dyn:
                old = initial_out[min(t, switch) :]
                new = None if t < trigger else candidate[max(0, t - switch) :]
                images.append(chase(model, r, w, q, t, old, ACT, focus, new))
            else:
                images.append(chase(model, r, w, q, t, plan[t : turn + 1], ACT, focus))
    height = H + LOCAL + 370
    fig = plt.figure(figsize=(WIDTH / 300, height / 300), dpi=300)
    axes = [fig.add_axes([0, (LOCAL + 235) / height, 1, H / height])]
    axes.extend(
        fig.add_axes([i * (SIDE + GAP) / WIDTH, (110) / height, SIDE / WIDTH, LOCAL / height])
        for i in range(3)
    )
    for i, (ax, (pic, marks), tick, label) in enumerate(zip(axes, images, [end] + times, titles)):
        ax.imshow(pic, interpolation="none")
        ax.set_autoscale_on(False)
        mark_motion(ax, pic.shape, marks)
        ax.axis("off")
        ax.text(
            0.5,
            -32 / pic.shape[0],
            f"({chr(97 + i)})  {label}  ·  {tick / 10:.1f} s",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=15.5,
            color="#152D41",
        )
    style = [(ACT, "-", "Outbound"), (RET, "-", "Return"), (OLD, "-", "Planned path")]
    if dyn:
        style = [
            (ACT, "-", "Outbound"),
            (RET, "-", "Return"),
            (OLD, "-", "Initial plan"),
            (NEW, "--", "Revised plan"),
            (MOT, "-", "Moving obstacle"),
        ]
    fig.legend(
        handles=[Line2D([], [], color=c, lw=2.5, ls=ls, label=t) for c, ls, t in style],
        loc="upper center",
        ncol=len(style),
        columnspacing=0.75,
        handlelength=1.5,
        handletextpad=0.35,
        frameon=False,
        fontsize=15.5,
        borderaxespad=0.2,
    )
    fig.canvas.draw()
    top, left, _, right = [ax.get_window_extent() for ax in axes]
    np.testing.assert_allclose([top.x0, top.x1], [left.x0, right.x1], atol=1e-6)
    name = "figure_8" if dyn else "figure_7"
    save(fig, name)


if __name__ == "__main__":
    spec = json.loads((DATA / "static/static_frames.json").read_bytes())
    render("static", times=spec["ticks"][1:], focus=spec["focus_ids"])
    render("dynamic")
