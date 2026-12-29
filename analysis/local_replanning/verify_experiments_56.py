"""Independent checks using the same flight-envelope functions as Experiments 1–4."""

from .locked_scenes import MOTION_SHA256, OriginalWorld
from .experiments_56 import OUT, app, World, START, GOAL, MAP_SHA256, np, json, hashlib, clearance
import sys


from analysis.sortieflow.replay_envelope import FlightHistory, engine, angles_load

LIMITS = {
    "V": (10, 20),
    "h": (0, 120),
    "phi": (-50, 50),
    "gamma": (-5, 25),
    "alpha": (-23, 16),
    "beta": (-19, 19),
    "nz": (0, 2),
}


def minimum_radius(p):
    d = np.diff(p[:, :2], axis=0)
    a, b = d[:-1], d[1:]
    twice = 2 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1)
    return float(
        np.divide(lengths, twice, out=np.full_like(lengths, np.inf), where=twice > 0).min()
    )


def record(name):
    static = OUT.parents[1] / "sortieflow/static"
    return (static if name.startswith("static") else OUT) / name


def audit():
    # The shadow flight holds obstacles at their initial positions.
    names = ["static", "dynamic", "frozen_trace"]
    h = FlightHistory()
    simulate = engine(h.model)
    init = np.repeat(h.trims[4:5], len(names), axis=0)
    init[:, :3] = START
    commands = [np.load(record(name + ".npz"))["commands"] for name in names]
    longest = max(map(len, commands))
    inputs = np.stack([np.pad(c, ((0, longest - len(c)), (0, 0)), mode="edge") for c in commands])
    paths = np.asarray(simulate(init, inputs))
    result = {}
    for i, name in enumerate(names):
        kind = "static" if name == "static" else "dynamic"
        shadow = name == "frozen_trace"
        scene = World(kind)
        z = np.load(record(name + ".npz"))
        log = json.loads((record(kind + ".json")).read_bytes())
        assert log["weights"] == hashlib.sha256(app.WEIGHTS.read_bytes()).hexdigest()
        assert log["map_sha256"] == MAP_SHA256
        if kind == "dynamic":
            assert log["motion_sha256"] == MOTION_SHA256
            np.testing.assert_array_equal(scene.at(0.0), OriginalWorld("dynamic").at(0.0))
        row = log["metrics"]
        x = z["positions_enu"]
        assert np.array_equal(x, z["qpos"][:, :3]) and len(x) == len(commands[i]) * 25 + 1
        assert np.allclose(x[0], START) and len(commands[i]) <= 1600
        assert z["contact_count"].max() == 0
        arrivals = np.flatnonzero(np.linalg.norm(x[::25] - GOAL, axis=1) <= 2.0)
        split = int(arrivals[0]) if len(arrivals) else None
        complete = split is not None and np.linalg.norm(x[-1] - START) <= 2.0
        if shadow:
            assert complete
            m = np.load(OUT / "no_replan.npz")["positions_enu"]
            np.testing.assert_array_equal(x[: len(m)], m)
            live = scene.at(0.004 * np.arange(len(m)))[:, scene.dynamic]
            assert app.intersects(m, live, margin=0.0) and not app.intersects(
                m[:-1], live[:-1], margin=0.0
            )
            assert clearance(m, live)[-1] < 0
        else:
            assert split == row["goal_tick"] and bool(complete) == row["success"]
        for j in range(0, len(x) - 1, 2000):
            block = x[j : j + 2001]
            boxes = scene.at(
                np.zeros(len(block)) if shadow else (np.arange(len(block)) + j) * 0.004
            )
            assert not app.intersects(block, boxes)
            if not shadow:
                np.testing.assert_allclose(
                    clearance(block, boxes), z["clearance"][j : j + len(block)]
                )
        gaps = np.concatenate(
            [
                clearance(
                    x[k : k + 2000],
                    scene.at(np.arange(k, min(k + 2000, len(x))) * (0.0 if shadow else 0.004)),
                )
                for k in range(0, len(x), 2000)
            ]
        )
        dist = np.linalg.norm(np.diff(x, axis=0), axis=1)
        edge = np.abs((x[1:, 1] + x[:-1, 1]) * 0.5) >= 90
        if not shadow:
            assert np.isclose(row["clearance_m"], gaps.min())
            assert np.isclose(dist.sum(), row["length_m"])
        s = np.vstack([init[i, :10], paths[i, : len(x) - 1]])
        err = float(np.max(np.linalg.norm(s[:, :3] - x, axis=1)))
        assert err < 1.0e-4, err
        v = dict(
            V=z["airspeed_m_s"],
            h=x[:, 2],
            phi=np.rad2deg(z["roll_rad"]),
            gamma=np.rad2deg(z["flight_path_rad"]),
            **angles_load(s[:, 3:7], s[:, 7:10]),
        )
        assert all(np.all(np.isfinite(a)) for a in v.values())
        bounds = {k: [float(np.min(a)), float(np.max(a))] for k, a in v.items()}
        mcv = max(
            max(lo - bounds[k][0], bounds[k][1] - hi, 0.0) / (hi - lo)
            for k, (lo, hi) in LIMITS.items()
        )
        info = dict(
            min_radius_004=minimum_radius(x),
            min_radius_100=minimum_radius(x[::25]),
            bounds=bounds,
            mcv=mcv,
            position_delta_m=err,
            samples=len(x),
            min_gap_time_s=int(gaps.argmin()) * 0.004,
            clearance_m=float(gaps.min()),
            distance_m=float(dist.sum()),
            edge_m=float(dist[edge].sum()),
            edge_pct=float(100 * dist[edge].sum() / dist.sum()),
            goal_tick=split,
            round_trip=bool(complete),
            t_end=(len(x) - 1) * 0.004,
            home_error_m=float(np.linalg.norm(x[-1] - START)) if complete else None,
        )
        if split:
            for key, t in [("outbound", slice(0, split * 25)), ("return", slice(split * 25, None))]:
                info[key + "_edge_pct"] = float(100 * dist[t][edge[t]].sum() / dist[t].sum())
        assert mcv == 0
        assert min(info["min_radius_004"], info["min_radius_100"]) >= 17
        plan = np.load(record("static_nominal.npz" if kind == "static" else "dynamic_start.npz"))
        start = 0
        if name == "dynamic":
            ev = log["events"]
            assert row["success"] and len(ev) == row["replans"] == row["switches"]
            for e in ev:
                tick = round(e["actual_switch_s"] * 10)
                assert tick - round(e["trigger_s"] * 10) == (9 if e["leg"] == "outbound" else 18)
                assert e["state_delta_max"] == 0 and not e["failure"]
                np.testing.assert_array_equal(
                    z["commands"][start:tick], plan["cmd"][: tick - start]
                )
                np.testing.assert_allclose(
                    x[start * 25 : tick * 25 + 1 : 25],
                    plan["path"][: tick - start + 1],
                    atol=1e-4,
                    rtol=0,
                )
                start = tick
                num = -e["event"] if "background" in e else e["event"]
                plan = np.load(OUT / "staged_flight" / f"candidate_{num:03d}.npz")
        np.testing.assert_array_equal(
            z["commands"][start:], plan["cmd"][: len(commands[i]) - start]
        )
        np.testing.assert_allclose(
            x[start * 25 :: 25], plan["path"][: len(commands[i]) - start + 1], atol=1e-4, rtol=0
        )
        print(name, info["min_radius_004"], info["mcv"], info["home_error_m"], flush=True)
        result[name] = info
    return result


if __name__ == "__main__":
    from .staged_flight import verify_locked_inputs

    verify_locked_inputs()
    audit()
