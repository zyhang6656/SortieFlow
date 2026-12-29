"""Aggregate paired city flights on the 100 ms and 4 ms grids."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from analysis.four_experiments.geometry import radius
from .experiment_paths import HERE, OUTPUT
from .methods import METHODS, PROPOSED_METHOD

BASE = HERE.parent / "four_experiments"
LABELS = dict(METHODS, FM=PROPOSED_METHOD)


def read(file):
    return json.loads(file.read_bytes())


def collect(repeat=False):
    cities = HERE / ("repeat/cities" if repeat else "cities")
    baselines = BASE / ("repeat" if repeat else "data/baselines")
    trials = cities / "trials.csv"
    assert (
        read(cities / "complete.json")["trials"] == hashlib.sha256(trials.read_bytes()).hexdigest()
    )
    rows = []
    for trial in pd.read_csv(trials).itertuples():
        route = f"city{trial.count}/{trial.seed}"
        task = BASE / f"data/paired_maps/city{trial.count}/maps/{trial.seed}.json"
        assert hashlib.sha256(task.read_bytes()).hexdigest() == trial.map_sha256
        for method in LABELS:
            if method == "FM":
                entry = trial._asdict()
                trace = cities / route / "mjx_trace.npz"
            else:
                folder = baselines / route / method
                entry = read(folder / "result.json")
                assert entry["map_sha256"] == trial.map_sha256 and entry["method"] == (
                    "SAS*+JITEP" if method == "JITEP" else method
                )
                trace = folder / ("trajectory.npz" if method == "Spline" else "flight.npz")
            ok = entry["feasible"]
            if entry["complete"]:
                with np.load(trace) as flight:
                    dense = radius(flight["positions_enu"])
                ok = ok and dense >= 17 - 1e-8
            rows.append(
                dict(
                    count=trial.count,
                    seed=trial.seed,
                    map_sha256=trial.map_sha256,
                    method=method,
                    complete=entry["complete"],
                    feasible_100ms=entry["feasible"],
                    length_m=entry["length_m"] if entry["complete"] else np.nan,
                    planning_s=entry["planning_s"],
                    feasible=ok,
                )
            )
    df = pd.DataFrame(rows)
    assert len(df) == 800 and not df.duplicated(["count", "seed", "method"]).any()
    assert df.groupby(["count", "method"]).size().eq(100).all()
    return df


def safety():
    from .flight_metrics import envelope

    path = HERE / "experiments/tables"
    limits = {
        r.state: (r.lower, r.upper) for r in pd.read_csv(path / "flight_limits.csv").itertuples()
    }
    data = pd.read_csv(path / "intrusion.csv").merge(
        pd.read_csv(path / "flight_extrema.csv"),
        on=["count", "seed", "method"],
        validate="one_to_one",
    )
    assert (
        data.position_delta_m.max() < 0.001
        and data.loc[data.contacts > 0, "replay"].eq("MJX").all()
    )
    data["method"] = data.method.replace(LABELS)
    data["MCV"] = [
        envelope({k: [r[k + "_min"], r[k + "_max"]] for k in limits}, limits)[1]
        for _, r in data.iterrows()
    ]
    return data.groupby(["count", "method"]).agg(
        n=("seed", "size"), mean_MCV=("MCV", "mean"), mean_MID_m=("MID_m", "mean")
    )


def main(repeat):
    df = collect(repeat)
    out = (HERE / "repeat" if repeat else OUTPUT) / "tables"
    out.mkdir(exist_ok=True, parents=True)
    keys = ["count", "seed", "method"]
    if not repeat:
        expected = pd.read_csv(HERE / "experiments/tables/trials.csv")
        expected["method"] = expected.method.replace({"SAS*+JITEP": "JITEP"})
        pd.testing.assert_frame_equal(
            df.sort_values(keys, ignore_index=True),
            expected.sort_values(keys, ignore_index=True),
            atol=1e-10,
            rtol=1e-12,
        )
    df.to_csv(out / "trials.csv", index=False)
    if not repeat:
        metrics = safety()
    paired = []
    for count, group in df.groupby("count"):
        summary = group.groupby("method").agg(
            length_m=("length_m", "mean"),
            planning_s=("planning_s", "mean"),
            planned_pct=("complete", "sum"),
            feasible_pct=("feasible", "sum"),
        )
        summary = summary.loc[list(LABELS)].rename(index=LABELS)
        if not repeat:
            summary = summary.join(metrics.loc[count], validate="one_to_one")
            expected = pd.read_csv(HERE / f"experiments/tables/city{count}.csv").set_index("method")
            pd.testing.assert_frame_equal(summary, expected, atol=1e-10, rtol=1e-12)
        summary.to_csv(out / f"city{count}.csv")
        print(count, summary, sep="\n")
        plans = group[group.complete].set_index(["method", "seed"])
        for m in ("JITEP", "SFC", "Spline"):
            a, b = plans.loc["FM"].align(plans.loc[m], join="inner", axis=0)
            paired.append(
                dict(
                    buildings=count,
                    baseline=LABELS[m],
                    n=len(a),
                    fm_length_m=a.length_m.mean(),
                    base_length_m=b.length_m.mean(),
                    fm_time_s=a.planning_s.mean(),
                    base_time_s=b.planning_s.mean(),
                )
            )
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true")
    main(parser.parse_args().repeat)
