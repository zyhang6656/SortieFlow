"""Incremental obstacle updates with fixed-deadline flight switches."""

import json
import numpy as np
import torch
from time import perf_counter, sleep
from queue import SimpleQueue, Empty
from threading import Event
from . import incremental as inc
from .native.search import FastSearch
from ..local_replanning import DT, FIELDS, RemainingLeg, snapshot, conflict, intersects


def boxes_of(seen):
    return np.array([b for _, b in seen], dtype=float).reshape(-1, 6)


class SearchJob:
    """A single writer owns the tree; the flight thread only reads completed immutable proposals."""

    def __init__(self, start, origin, tick, deadline):
        self.start = start
        self.origin = origin
        self.deadline = deadline
        self.first = tick
        self.inbox = SimpleQueue()
        self.stop = Event()
        self.offered = None
        self.error = ""
        self.ready = []
        self.observations = []
        self.sampling = []
        self.idle = 0.0
        self.monitor = 0.0
        self.at_cut = None

    def finish(self):
        self.stop.set()
        self.inbox.put(None)

    def report(self, ev, plans, folder):
        self.future.result()
        s = self.search
        t = s.tree
        end = min(self.ended, self.deadline)
        accepted = self.at_cut
        if accepted is not None:
            plan, ready = accepted
            plans[ev["event"]] = plan
        else:
            ready = end
        status = "complete" if accepted else "failed"
        failure = "" if accepted else ev["failure"] or self.error
        info = dict(
            status=status,
            reason=failure,
            expanded=t.count["expanded"],
            attempts=t.count["attempts"],
            nearest_m=s.nearest,
            timing=dict(s.times),
        )
        ev.update(
            total_s=ready - self.start,
            projection_s=self.projected - self.start,
            search_s=ready - self.projected,
            completed_wall_s=(ready - self.origin if accepted else None),
            root=self.root.tolist(),
            root_returning=self.returning,
            expanded=info["expanded"],
            attempts=info["attempts"],
            search_status=status,
            batch_counts=dict(s.outcomes),
            search=info,
            offers=self.ready,
            stats=dict(t.count),
            observations=len(self.observations),
            idle_s=self.idle,
            monitor_s=self.monitor,
            maintenance_s=sum(t.time.values()),
            maintenance=dict(t.time),
            worker_s=self.ended - self.start,
            post_deadline_s=max(0.0, self.ended - self.deadline),
        )
        if "measured_at_switch" in ev:
            ev["state_delta_max"] = float(
                np.max(np.abs(np.array(ev["measured_at_switch"]) - self.root))
            )
        (folder / ("trace_%03d.json" % ev["event"])).write_text(
            json.dumps(dict(updates=self.observations, batches=self.sampling), indent=2)
        )
        print(
            "Event",
            ev["event"],
            status,
            round(ev["total_s"], 4),
            ev["failure"],
            dict(t.count),
            "tree maintenance",
            ev["maintenance_s"],
            flush=True,
        )


class Found(Exception):
    pass


def validate(edges, eng, previous):
    tr = inc._join(edges)
    u = np.vstack([e["controls"] for e in edges])
    p = tr["positions_enu"]
    check = inc.validate_native_trace(
        tr, u, dt_s=0.1, previous_speed=previous, obstacles=eng.obstacles, bounds=eng.bounds
    )
    return bool(check.valid and not inc.radius_failures(p[None], [len(p)])[0]), p, inc.physical(u)


class Leg(FastSearch):
    def __init__(self, *args):
        super().__init__(*args)
        if self.tree.root.returning:
            return
        orig = self.tree.add

        def add(node, direction, xyz, key=None):
            if not node.returning:
                return orig(node, direction, xyz, key)
            edges = inc.route_to(node)
            valid, path, cmd = validate(edges, self.p.engine, self.previous)
            if not valid:
                return
            self.node = node
            self.candidate = dict(
                path=path,
                cmd=cmd,
                split=len(cmd),
                guides=np.stack([e["guides"] for e in edges]),
                ticks=np.array([e["ticks"] for e in edges]),
                expanded=self.tree.count["expanded"],
            )
            self.tree.hold(node, direction, xyz)
            raise Found

        self.tree.add = add

    def batch(self):
        try:
            return super().batch()
        except Found:
            self.tree.flush()
            return True


@torch.inference_mode()
def home(solver, front, seen, stop, ev):
    now = perf_counter()
    p = front.candidate
    s = FastSearch(
        solver,
        front.node.state,
        True,
        float(p["cmd"][-1, 2]),
        p["path"][-2],
        front.tree.fixed,
        boxes_of(seen),
    )
    status = "cancelled"
    result = None
    while not stop.is_set():
        if not s.batch():
            status = "exhausted"
            break
        if s.candidate:
            edges = inc.route_to(front.node) + inc.route_to(s.tree.solution[0])
            ok, path, cmd = validate(edges, s.p.engine, front.previous)
            status = "valid" if ok else "invalid_join"
            if ok:
                result = dict(
                    path=path,
                    cmd=cmd,
                    split=p["split"],
                    guides=np.stack([e["guides"] for e in edges]),
                    ticks=np.array([e["ticks"] for e in edges]),
                )
            break
    ev["background"] = dict(
        status=status, seconds=perf_counter() - now, expanded=s.tree.count["expanded"]
    )
    print("Background", ev["background"], flush=True)
    return result


class Worker(SearchJob):
    @torch.inference_mode()
    def run(self, solver, state, prefix, fixed, seen, returning):
        crossed = returning
        for cmd in prefix:
            state, tr = solver.world.engine.run(state, cmd, 1)
            pos = np.asarray(tr["positions_enu"])
            crossed = crossed or np.linalg.norm(pos[-1] - solver.goal) <= 2.0
        self.root = solver.p.engine.initial_state(state)
        self.returning = bool(crossed)
        self.projected = perf_counter()
        s = self.search = Leg(
            solver, self.root, self.returning, float(prefix[-1, 2]), pos[0], fixed, boxes_of(seen)
        )
        t = s.tree
        tick = self.first
        while not self.stop.is_set() and perf_counter() < self.deadline:
            try:
                obs = self.inbox.get_nowait()
            except Empty:
                if s.candidate is not None:
                    if self.offered is None:
                        now = perf_counter()
                        if now > self.deadline:
                            break
                        item = (s.candidate, now)
                        self.ready.append(
                            dict(
                                tick=tick,
                                completed_wall_s=now - self.origin,
                                elapsed_s=now - self.start,
                                expanded=t.count["expanded"],
                                attempts=t.count["attempts"],
                            )
                        )
                        self.offered = item
                    before = perf_counter()
                    obs = self.inbox.get()
                    self.idle += perf_counter() - before
                else:
                    before = perf_counter()
                    if not s.batch():
                        self.error = "open_set_exhausted"
                        break
                    self.sampling.append(
                        dict(
                            tick=tick,
                            begin_s=before - self.origin,
                            end_s=perf_counter() - self.origin,
                            expanded=t.count["expanded"],
                            attempts=t.count["attempts"],
                        )
                    )
                    continue
            if obs is None:
                break
            tick, seen = obs
            before = perf_counter()
            prev = t.version
            s.update(boxes_of(seen))
            if s.candidate is None:
                self.offered = None
            row = dict(
                tick=tick,
                seen=[k for k, b in seen],
                begin_s=before - self.origin,
                end_s=perf_counter() - self.origin,
            )
            if t.version != prev:
                row.update(t.log[-1])
            self.observations.append(row)
        self.ended = perf_counter()


def fly(solver, initial, cfg, pool, folder, scene):
    ids = np.flatnonzero(scene.dynamic)
    fixed = scene.base[~scene.dynamic]
    detector = RemainingLeg()
    native, model = solver.world.engine, solver.p.engine
    state = solver.world.initial
    plan, begin, split = initial, 0, None
    events, plans, records, commands, clock = [], {}, [], [], []
    task, reason, switch = None, "", None
    jobs = []
    bg = None
    cancel = Event()
    # Compile both observation and the 25-step flight transition before starting the clock.
    # JAX specializes the initial trim and the propagated MJX state separately.
    # Exercise both signatures, then start the flight from the untouched initial state.
    warm_state = state
    for cmd in initial["cmd"][:3]:
        model.features(model.initial_state(warm_state))
        warm_state, first = native.run(warm_state, cmd, 1)
        np.asarray(first["positions_enu"])
    origin = perf_counter()
    for tick in range(1601):
        due = origin + tick * DT
        sleep(max(0.0, due - perf_counter()))
        now = perf_counter()
        x = model.initial_state(state)
        feature = model.features(x)
        pos = feature[:3]
        if split is None and np.linalg.norm(pos - solver.goal) <= 2.0:
            split = tick
        if split is not None and np.linalg.norm(pos - solver.home) <= 2.0:
            break
        if tick == 1600:
            reason = "timeout"
            break
        off = tick - begin
        if bg is not None and (bg.done() or off >= len(plan["cmd"])):
            if not bg.done():
                reason = "return_not_ready"
                break
            full = bg.result()
            bg = None
            if full is None:
                reason = "return_search_failed"
                break
            plan = full
            plans[-len(events)] = full
        if off >= len(plan["cmd"]):
            reason = "exhausted"
            break
        seen = snapshot(scene, tick, feature)
        returning = split is not None
        req = detector.check(plan, off, seen, returning)
        entry = dict(
            tick=tick,
            wall_s=now - origin,
            trigger=bool(req is not None),
            pending=len(events) if task else 0,
            seen=[int(ids[i]) for i, _ in seen],
        )
        clock.append(entry)
        if task is not None:
            ev = events[-1]
            if tick == switch:
                ev["switch_observations"] = {str(ids[i]): b.tolist() for i, b in seen}
                ev["measured_at_switch"] = x.tolist()
            if task.future.done():
                task.future.result()
                if task.error:
                    reason = task.error
                    break
            if tick < switch:
                task.inbox.put((tick, seen))
                offer = task.offered
                if offer is not None:
                    check_time = perf_counter()
                    blocked = detector.check(offer[0], 0, seen, task.returning)
                    entry["offered_safe"] = bool(blocked is None)
                    task.monitor += perf_counter() - check_time
                remaining = plan["path"][off : off + switch - tick + 1]
                danger = conflict(remaining, seen)
                if danger is not None:
                    ev["blocking_id"] = int(ids[danger])
                    reason = "committed_path_unsafe"
                    break
            else:
                assert tick == switch
                task.at_cut = task.offered
                task.finish()
                if task.at_cut is None or task.at_cut[1] > due:
                    reason = "missed_switch_deadline"
                    break
                candidate, ready = task.at_cut
                expected = task.root
                ev["root_returning"] = task.returning
                ev["state_delta_max"] = float(np.max(np.abs(x - expected)))
                ev["position_delta_m"] = float(np.linalg.norm(pos - expected[:3]))
                if not np.array_equal(x, expected) or returning != ev["root_returning"]:
                    reason = "switch_state_mismatch"
                    break
                hazard = detector.check(candidate, 0, seen, returning)
                if hazard is not None:
                    ev["blocking_id"] = int(ids[detector.trigger_id])
                    reason = "new_path_unsafe_at_switch"
                    break
                ev.update(actual_switch_s=tick / 10, switch_wall_s=perf_counter() - origin)
                print(
                    "Switched",
                    tick / 10,
                    "s. Search",
                    round(ready - task.start, 4),
                    "s",
                    flush=True,
                )
                if not task.returning:
                    cancel = Event()
                    bg = pool.submit(home, solver, task.search, seen, cancel, ev)
                plan, begin, off, task, req = candidate, tick, 0, None, None
        if task is None and req is not None:
            if bg is not None:
                cancel.set()
                bg = None
            leg = "return" if returning else "outbound"
            count = cfg[leg]["ticks"]
            switch = tick + count
            prefix = plan["cmd"][off : off + count]
            ev = dict(
                event=len(events) + 1,
                leg=leg,
                trigger_s=tick / 10,
                target_id=int(ids[detector.trigger_id]),
                scheduled_s=switch / 10,
                actual_switch_s=None,
                failure="",
                trigger_observations={str(ids[i]): b.tolist() for i, b in seen},
            )
            events.append(ev)
            entry["pending"] = len(events)
            if (
                len(prefix) != count
                or conflict(plan["path"][off : off + count + 1], seen) is not None
            ):
                reason = "no_safe_committed_path"
                break
            start = perf_counter()
            ev["trigger_wall_s"] = start - origin
            task = Worker(start, origin, tick, origin + switch * DT)
            jobs.append((ev, task))
            task.future = pool.submit(
                task.run, solver, state, prefix.copy(), fixed, seen, returning
            )
            print("Trigger", tick / 10, "s, scheduled", switch / 10, "s", flush=True)
        cmd = plan["cmd"][off]
        entry["command_wall_s"] = perf_counter() - origin
        state, frame = native.run(state, cmd, 1)
        rec = {k: np.asarray(frame[k]) for k in FIELDS}
        records.append(rec)
        commands.append(cmd)
        # Evaluate the executed step against the true obstacle positions.
        violation = intersects(rec["positions_enu"], scene.at(tick * DT + np.arange(26) * 0.004))
        entry["end_wall_s"] = perf_counter() - origin
        if violation:
            reason = "safety_boundary"
            break
    end = perf_counter() - origin
    if events and events[-1]["actual_switch_s"] is None:
        events[-1]["failure"] = reason or "mission_ended"
        if task is not None:
            task.finish()
    cancel.set()
    if bg is not None:
        bg.result()
    for ev, job in jobs:
        job.report(ev, plans, folder)
        print(
            "EVENT",
            ev["trigger_s"],
            ev["total_s"],
            ev["expanded"],
            ev["actual_switch_s"],
            ev["failure"],
            ev["offers"],
            flush=True,
        )
    print("Clock stopped at", len(commands) / 10, "s", end, "wall", reason or "home", flush=True)
    trace = {
        k: np.concatenate([records[0][k][:1]] + [frame[k][1:] for frame in records]) for k in FIELDS
    }
    return trace, np.array(commands), events, plans, clock, end, reason, split
