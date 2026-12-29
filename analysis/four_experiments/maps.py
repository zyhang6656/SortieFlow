"""Generate and verify paired maps with 54 and 72 buildings."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data/paired_maps"
SOURCE = ROOT / "analysis/four_experiments/source_maps"
COUNTS = (54, 72)
MIN_WIDTH = 18.0 * 0.9
GAP = 10.0
sys.path.insert(0, str(ROOT))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def columns(boxes):
    return np.asarray([[o[k] for k in ("x_m", "y_m", "sx_m", "sy_m")] for o in boxes])


def locations(old, relaxation):
    # Integer representatives of unit cells cover the entire continuous domain.
    # In upper-bound mode, each old exclusion rectangle shrinks by half a cell.
    x, y = np.meshgrid(np.arange(-285, 286), np.arange(-92, 93))
    ok = np.ones(x.shape, bool)
    for cx, cy, w, h in old:
        ok &= (abs(x - cx) >= (w + MIN_WIDTH) / 2 + GAP - relaxation) | (
            abs(y - cy) >= (h + MIN_WIDTH) / 2 + GAP - relaxation
        )
    return np.column_stack([x[ok], y[ok]])


def cover(points):
    # A 26-by-26 block of integer centers spans 25 m, plus 1 m of
    # rounding uncertainty. Two real centers inside cannot be 26.2 m apart
    # along either axis. Every such block holds at most one extra building.
    best = None
    for swap in (False, True):
        for sign in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            rem = (points[:, ::-1] if swap else points) * sign
            squares = []
            while len(rem):
                x = int(rem[:, 0].min())
                y = int(rem[rem[:, 0] == x, 1].min())
                strip = rem[rem[:, 0] <= x + 25, 1]
                hist = np.bincount(
                    strip - strip.min(), minlength=int(strip.max() - strip.min() + 1)
                )
                prefix = np.r_[0, hist.cumsum()]
                starts = np.arange(y - 25, y + 1)
                score = (
                    prefix[np.clip(starts + 26 - strip.min(), 0, len(hist))]
                    - prefix[np.clip(starts - strip.min(), 0, len(hist))]
                )
                lo = int(starts[score.argmax()])
                corners = np.array([[x, lo], [x + 25, lo + 25]]) * sign
                if swap:
                    corners = corners[:, ::-1]
                squares.append(corners.min(axis=0).tolist())
                rem = rem[~((rem[:, 0] <= x + 25) & (rem[:, 1] >= lo) & (rem[:, 1] <= lo + 25))]
            if best is None or len(squares) < len(best):
                best = squares
    covered = np.zeros(len(points), bool)
    for lo in best:
        covered |= np.all((points >= lo) & (points <= np.array(lo) + 25), axis=1)
    assert covered.all()
    return best


def construct(task, points, rng):
    old = columns(task["scene"]["obstacles"])
    endpoints = np.array([task["start_enu"], task["goal_enu"]])
    best = []
    for attempt in range(80):
        remaining = points.copy()
        boxes = []
        while len(remaining) and len(boxes) < 18:
            j = rng.integers(len(remaining))
            x, y = map(float, remaining[j])
            remaining[j] = remaining[-1]
            remaining = remaining[:-1]
            # Mix ordinary footprints with smaller legal ones in tight gaps.
            high = 27.0 if attempt < 40 else 19.0
            w, h = rng.uniform(MIN_WIDTH, high, 2)
            occupied = np.vstack([old, columns(boxes)]) if boxes else old
            if np.any(
                (abs(occupied[:, 0] - x) < (occupied[:, 2] + w) / 2 + GAP)
                & (abs(occupied[:, 1] - y) < (occupied[:, 3] + h) / 2 + GAP)
            ):
                continue
            band = (
                (60.0, 80.0)
                if abs(x) <= 220 and abs(y) <= 45
                else [(10.0, 30.0), (40.0, 70.0), (80.0, 110.0)][
                    rng.choice(3, p=[0.25, 5 / 12, 1 / 3])
                ]
            )
            height = rng.uniform(*band)
            if np.any(
                np.all(
                    np.abs(endpoints - [x, y, height / 2]) <= np.array([w, h, height]) / 2 + 3,
                    axis=1,
                )
            ):
                continue
            if (
                x + w / 2 + 3 >= endpoints[0, 0]
                and x - w / 2 - 3 <= endpoints[0, 0] + 45
                and abs(y - endpoints[0, 1]) <= h / 2 + 3
                and abs(height / 2 - endpoints[0, 2]) <= height / 2 + 3
            ):
                continue
            boxes.append(
                dict(
                    kind="box",
                    x_m=x,
                    y_m=y,
                    z_m=height / 2,
                    sx_m=w,
                    sy_m=h,
                    sz_m=height,
                    name=f"infill_{len(boxes):02d}",
                )
            )
            remaining = remaining[
                (abs(remaining[:, 0] - x) >= (MIN_WIDTH + w) / 2 + GAP)
                | (abs(remaining[:, 1] - y) >= (MIN_WIDTH + h) / 2 + GAP)
            ]
        if len(boxes) > len(best):
            best = boxes
        if len(best) == 18:
            break
    return best


def write_map(count, seed, raw):
    path = OUT / f"city{count}" / "maps" / f"{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return dict(seed=seed, split="test", buildings=count, path=f"maps/{seed}.json", sha256=sha(raw))


def validate_pair(a, b):
    from scenes.scene_spec import ObstacleSpec, _clear_of_existing

    small, big = json.loads(a), json.loads(b)
    obs = big["scene"]["obstacles"]
    assert len(obs) == 72 and len(small["scene"]["obstacles"]) == 54
    specs = [ObstacleSpec(**o) for o in obs]
    for i, o in enumerate(specs):
        assert _clear_of_existing(o, specs[:i], GAP)
        o.validate(big["scene"]["length_m"], big["scene"]["width_m"], big["scene"]["height_m"])
    del obs[54:]
    assert small == big


def approved_seeds():
    report = json.loads((OUT / "audit.json").read_bytes())
    if len(report) != 100 or not all(r["status"] == "verified" for r in report):
        raise RuntimeError(
            "The 100 original 54/72 pairs have not all passed geometry verification."
        )
    manifests = [json.loads((OUT / f"city{n}" / "manifest.json").read_bytes()) for n in COUNTS]
    ids = [r["seed"] for r in report]
    for n, entries in zip(COUNTS, manifests):
        assert [e["seed"] for e in entries] == ids and len(set(ids)) == 100
        for e in entries:
            assert sha((OUT / f"city{n}" / e["path"]).read_bytes()) == e["sha256"]
    return ids


def main():
    from scenes.expert_maps import mild_task

    OUT.mkdir(exist_ok=True)
    archive = {r["seed"]: r for r in json.loads((SOURCE / "manifest.json").read_bytes())}
    rows = []
    manifests = {n: [] for n in COUNTS}
    seed = 4099
    while len(rows) < 100:
        seed += 1
        if seed in archive:
            e = archive[seed]
            raw = (SOURCE / e["path"]).read_bytes()
            assert sha(raw) == e["sha256"]
        else:
            raw = json.dumps(asdict(mild_task(seed, "test")), indent=2).encode()
        task = json.loads(raw)
        obs = task["scene"]["obstacles"]
        if len(obs) != 54:
            continue
        manifests[54].append(write_map(54, seed, raw))
        old = columns(obs)
        squares = cover(locations(old, 0.50000001))
        row = dict(
            seed=seed,
            source="archive" if seed in archive else "original_generator",
            original_sha256=sha(raw),
            upper_bound=len(squares),
            cover_lower_left=squares,
        )
        if len(squares) < 18:
            row.update(status="proved_impossible")
        else:
            extra = construct(task, locations(old, 0.0), np.random.default_rng(seed))
            if len(extra) == 18:
                obs.extend(extra)
                dense = json.dumps(task, indent=2).encode()
                validate_pair(raw, dense)
                manifests[72].append(write_map(72, seed, dense))
                row.update(status="verified")
            else:
                row.update(status="search_inconclusive", constructed=len(extra))
        rows.append(row)
    for n, entries in manifests.items():
        folder = OUT / f"city{n}"
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(entries, indent=2))
    (OUT / "audit.json").write_text(json.dumps(rows, indent=2))
    from collections import Counter

    print(Counter(r["status"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
