"""Shared plot styles and flight records."""

from pathlib import Path
import os
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .labels import DISPLAY_NAMES, JITEP_LABEL
import numpy as np

DATA = Path(__file__).resolve().parents[1]
ROOT = DATA.parents[1]
from analysis.sortieflow.plotting.style import apply_style, COLORS as PALETTE

apply_style()
plt.rcParams.update({"font.size": 10, "axes.labelpad": 2, "pdf.fonttype": 42})
EXP = DATA / "experiments"
TD = EXP / "tables"
FIG = DATA / "figures"
FIG.mkdir(exist_ok=True, parents=True)
DYNAMIC = ROOT / "analysis/local_replanning/timed_results"
METHODS = dict(FM="SortieFlow", JITEP=JITEP_LABEL, SFC="SFC-SCP", Spline="A-B-spline")
COLORS = dict(zip(METHODS, PALETTE))


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), dpi=300)
    plt.close(fig)


def cases(seed):
    rows = pd.read_csv(EXP / f"fixed_{seed}/outcomes.csv")
    rows["method"] = rows.method.replace({"SAS*+JITEP": "JITEP"})
    assert list(rows.method) == list(METHODS)
    return rows.itertuples()


def planned(row):
    with np.load(ROOT / row.reference_path) as z:
        if row.method == "SFC":
            return z["nodes"][:, :3]
        if row.method == "Spline":
            return np.vstack([z[k + "_states"][:, :3] for k in ("outbound", "inbound")])
        return z["trajectory_positions_enu"]
