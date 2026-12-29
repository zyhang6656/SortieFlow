"""Locked scenes 51007 and 52008. Run from repository root using -m."""

from . import environment as app
from .locked_scenes import (
    World,
    START,
    GOAL,
    MAP_SHA256,
    MOTION_SHA256,
    OUT,
    WEIGHT_SHA256,
    RANKING_SHA256,
)
from algorithms.sortieflow import planner as gl
from algorithms.sortieflow.local_replanning import (
    HybridRollingFM,
    obstacles,
    visible,
    intersects,
    clearance,
)
from algorithms.common.rollout.replay import evaluate_trace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import time
import hashlib
import json


OUT.mkdir(exist_ok=True)
DT = 0.1
FIELDS = ("positions_enu", "qpos", "roll_rad", "flight_path_rad", "airspeed_m_s", "contact_count")


def physical(u):
    c = u.copy()
    c[:, 0] *= np.deg2rad(50.0)
    c[:, 1] *= np.deg2rad(np.where(u[:, 1] >= 0, 25.0, 5.0))
    c[:, 2] = 15.0 + 5.0 * u[:, 2]
    return c


def risk(path, box, margin=3.0):
    return intersects(path, np.broadcast_to(box, (len(path), 1, 6)), margin=margin)


class Solver:
    def __init__(self):
        if (
            hashlib.sha256(app.WEIGHTS.read_bytes()).hexdigest() != WEIGHT_SHA256
            or hashlib.sha256((app.WEIGHTS.parent / "ranking.npz").read_bytes()).hexdigest()
            != RANKING_SHA256
        ):
            raise ValueError("FM weights or ranking table changed")
        torch.set_num_threads(2)
        self.goal, self.home = GOAL, START
        self.world = app.flight_world(dict(start=START, goal=GOAL, obstacles=[]))
        self.p = HybridRollingFM(self.world.engine)
        print(self.p.device, flush=True)

    @torch.inference_mode()
    def search(self, state, boxes, returning=False, speed=15.0, prior=None, budget=40.0, **options):
        p = self.p
        cur = p.engine.initial_state(state)
        root = gl.Node(cur, p.engine.features(cur), None, [], returning, 0.0)
        p.engine.obstacles = obstacles(boxes)
        r, edges = gl.search_routes(
            SimpleNamespace(boxes=boxes),
            root,
            p.engine,
            p.predictor,
            p.device,
            p.table,
            GOAL,
            START,
            budget,
            previous_speed=speed,
            prior=prior,
            **options,
        )
        print(
            "search",
            len(boxes),
            r["status"],
            r.get("reason", ""),
            r["nearest_m"],
            r["expanded"],
            r["attempts"],
            round(r["wall_s"], 3),
            flush=True,
        )
        self.last_search = {
            k: r.get(k)
            for k in ["status", "reason", "expanded", "attempts", "wall_s", "nearest_m", "timing"]
        }
        if not edges:
            return
        return dict(
            path=r["trajectory"]["positions_enu"],
            cmd=physical(r["controls"]),
            split=r["split"],
            guides=np.stack([e["guides"] for e in edges]),
            ticks=np.array([e["ticks"] for e in edges]),
            wall_s=r["wall_s"],
            expanded=r["expanded"],
        )

    def fly(self, kind, plan, *, output):
        scene = World(kind)
        fixed = scene.base[~scene.dynamic]
        state = self.world.initial
        records, commands, events = [], [], []
        split = None
        active = plan
        begin = 0
        reason = []
        torch.manual_seed(42)
        for tick in range(1600):
            offset = tick - begin
            pos = START if not tick else records[-1]["positions_enu"][-1]
            if split is None and np.linalg.norm(pos - GOAL) <= 2.0:
                split = tick
            if split is not None and np.linalg.norm(pos - START) <= 2.0:
                break
            if offset >= len(active["cmd"]):
                reason.append("exhausted")
                break
            cmd = active["cmd"][offset]
            state, tr = self.world.engine.run(state, cmd, 1)
            rec = {k: np.asarray(tr[k]) for k in FIELDS}
            commands.append(cmd)
            records.append(rec)
            points = rec["positions_enu"]
            if intersects(points, scene.at(tick * DT + np.arange(26) * 0.004)):
                reason.append("safety_boundary")
                break
        else:
            reason.append("timeout")
        if not records:
            self.failed(kind, "no_motion", events, output=output)
            return
        trace = {
            k: np.concatenate([records[0][k][:1]] + [rec[k][1:] for rec in records]) for k in FIELDS
        }
        p = trace["positions_enu"]
        u = app.normalized(np.asarray(commands)[None])[0]
        res = evaluate_trace(
            trace, u, GOAL, START, 15.0, obstacles(fixed), self.world.engine.bounds
        )
        reason.extend(res["failures"])
        if app.radius_failures(p[None], [len(p)])[0]:
            reason.append("turn_radius_4ms")
        if app.radius_failures(p[None, ::25], [len(commands) + 1])[0]:
            reason.append("turn_radius")
        gap = np.concatenate(
            [
                clearance(p[j : j + 2500], scene.at(np.arange(j, min(j + 2500, len(p))) * 0.004))
                for j in range(0, len(p), 2500)
            ]
        )
        times = [e["ms"] for e in events]
        row = dict(
            scene=kind,
            seed=scene.seed,
            goal_tick=split,
            success=not reason,
            reason=",".join(reason),
            replans=len(times),
            mean_ms=float(np.mean(times)) if times else None,
            max_ms=max(times, default=None),
            initial_s=float(plan["wall_s"]),
            clearance_m=float(gap.min()),
            length_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            elapsed_s=len(commands) * DT,
            terminal_error_m=float(np.linalg.norm(p[-1] - START)),
        )
        print(row, flush=True)
        np.savez_compressed(output / (kind + ".npz"), **trace, commands=commands, clearance=gap)
        (output / (kind + ".json")).write_text(
            json.dumps(
                dict(
                    metrics=row,
                    events=events,
                    search=self.last_search,
                    map_sha256=MAP_SHA256,
                    motion_sha256=MOTION_SHA256 if kind == "dynamic" else None,
                    weights=hashlib.sha256(app.WEIGHTS.read_bytes()).hexdigest(),
                )
            ),
            encoding="utf8",
        )
        return row

    def failed(self, kind, reason, events=None, *, output):
        events = events or []
        times = [e["ms"] for e in events]
        row = dict(
            scene=kind,
            seed=World(kind).seed,
            goal_tick=None,
            success=False,
            reason=reason,
            replans=len(events),
            mean_ms=float(np.mean(times)) if times else None,
            max_ms=max(times, default=None),
            initial_s=self.last_search["wall_s"],
            clearance_m=None,
            length_m=None,
            elapsed_s=None,
            terminal_error_m=None,
        )
        (output / (kind + ".json")).write_text(
            json.dumps(
                dict(
                    metrics=row,
                    events=events,
                    search=self.last_search,
                    map_sha256=MAP_SHA256,
                    motion_sha256=MOTION_SHA256 if kind == "dynamic" else None,
                    weights=WEIGHT_SHA256,
                )
            ),
            encoding="utf8",
        )
