"""Flight histories at 4-ms resolution for the manuscript and report."""

from .labels import CONSTRAINT_NAMES
from .common import *
from matplotlib.lines import Line2D

LIMITS = dict(
    V=(10, 20),
    h=(0, 120),
    phi=(-50, 50),
    gamma=(-5, 25),
    alpha=(-23, 16),
    beta=(-19, 19),
    nz=(0, 2),
)
LABELS = [
    "Turn radius (m)",
    "Airspeed (m/s)",
    "Altitude (m)",
    "Roll angle (deg)",
    "Flight-path angle (deg)",
    "Angle of attack (deg)",
    "Sideslip angle (deg)",
    "Normal load factor",
]
HEAD = [CONSTRAINT_NAMES.get(label, label) for label in LABELS]
KEYS = ["R", "V", "h", "phi", "gamma", "alpha", "beta", "nz"]
TICKS = [
    [17, 30, 60, 120, 240],
    [10, 12, 14, 16, 18, 20],
    [0, 30, 60, 90, 120],
    [-50, -25, 0, 25, 50],
    [-5, 0, 5, 10, 15, 20, 25],
    [-23, -15, -5, 5, 16],
    [-19, -10, 0, 10, 19],
    [0, 0.5, 1, 1.5, 2],
]
LIM = [(14, 260), (9.3, 20.7), (-8, 128), (-56, 56), (-8, 27), (-26, 19), (-22, 22), (-0.14, 2.14)]


@plt.rc_context({"font.size": 10, "path.simplify": False})
def draw(flights):

    symbols = [
        r"$R$ (m)",
        r"$V$ (m/s)",
        r"$h$ (m)",
        r"$\phi$ (deg)",
        r"$\gamma$ (deg)",
        r"$\alpha$ (deg)",
        r"$\beta$ (deg)",
        r"$n_z$ (g)",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(8.35, 3.25), sharex=True)
    fig.subplots_adjust(left=0.053, right=0.993, bottom=0.17, top=0.913, hspace=0.23, wspace=0.285)
    for ax in axes[-1]:
        ax.set_xlabel("Flight time (s)", fontsize=11, labelpad=1)
    for i, (key, ax) in enumerate(zip(KEYS, axes.flat)):
        lo, hi = (17, np.inf) if key == "R" else LIMITS[key]
        ax.set_ylabel(symbols[i], fontsize=11, labelpad=0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="both", labelsize=9.5, pad=1.5)
        caption_pad = 27 if ax.get_subplotspec().is_last_row() else 3
        ax.annotate(
            "(" + chr(97 + i) + ")  " + HEAD[i].split(" (")[0],
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -caption_pad),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=11.5,
        )
        ax.set_xlim(0, 106)
        ax.set_ylim(*LIM[i])
        if key == "R":
            ax.set_yscale("log")
            ax.minorticks_off()
        ax.set_yticks(TICKS[i], [str(x) for x in TICKS[i]])
        ax.grid(axis="x", color="#e4e8ea", lw=0.5)
        for limit in (lo, hi):
            if np.isfinite(limit):
                ax.axhline(limit, ls=(0, (5, 3)), color="#292c31", lw=0.9, zorder=1)
        for j, (m, f) in enumerate(flights.items()):
            y = f[key]
            t = f.time_s
            ax.plot(
                t,
                y.clip(upper=260) if i == 0 else y,
                color=COLORS[m],
                lw=1.02 if j == 0 else 0.93,
                alpha=1,
                zorder=5 - j,
            )
    fig.align_ylabels(axes)
    handles = [Line2D([], [], color=c, lw=2, label=METHODS[m]) for m, c in COLORS.items()]
    handles.append(Line2D([], [], color="#292c31", ls="--", label="Limit"))
    fig.legend(
        handles=handles, loc="upper center", ncol=5, fontsize=11, frameon=False, borderaxespad=0
    )
    save(fig, "flight_constraints")


if __name__ == "__main__":
    draw({m: pd.read_csv(TD / f"curves_{m}.csv") for m in METHODS})
