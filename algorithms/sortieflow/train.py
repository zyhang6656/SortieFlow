"""Train full-window FM, retaining Adam and random streams across epoch limits."""

import argparse
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import msvcrt
import time
from pathlib import Path
from .prepare import DEST, OUT, SOURCE, sha, write_json
import torch
import numpy as np
from .state_dynamics import PackedDynamics, save
from .model import FixedWingFM, VERSION, features
from .state_flow_ops import coordinates, interpolate
from . import objective as prefix


class Data:
    def __init__(self, rows):
        arrays = {k: [] for k in ["initial", "states", "goal", "previous", "condition"]}
        for r in rows:
            file = OUT / r["path"]
            assert sha(file) == r["sha256"]
            with np.load(file) as z:
                for k in arrays:
                    arrays[k].append(z[k])
        self.initial = np.concatenate(arrays.pop("initial"))
        self.n = len(self.initial)
        for key, val in arrays.items():
            setattr(
                self, key, torch.as_tensor(np.concatenate(val), device="cuda", dtype=torch.float32)
            )
        self.x = self.states[:, 0].contiguous()
        assert torch.equal(self.goal, self.states[:, -1, :3])
        self.target = coordinates(self.states[:, 1:], self.x)
        self.boxes = self.condition[:, 13:].reshape(self.n, -1, 7)
        self.f = features(self.x, self.goal, self.previous, self.condition)

    def inputs(self, ids):
        batch = np.pad(ids, (0, 64 - len(ids)), mode="edge")
        return self.initial[batch], torch.as_tensor(batch, device="cuda")


def step(model, dyn, data, ids, opt):
    state, i = data.inputs(ids)
    n = len(ids)
    opt.zero_grad(set_to_none=True)
    t = torch.rand(64, device="cuda")
    target = data.target[i]
    target = prefix.masked_target(target, data.k[i])
    noisy = interpolate(torch.randn_like(target), target, t)
    u = model(noisy, t, model.context(data.f[i]), data.previous[i])
    path = dyn(state, u)
    j = i[:n]
    args = (path[:n], data.x[j], target[:n], data.goal[j], data.boxes[j], u[:n])
    loss, metrics = prefix.components(*args, data.k[j])
    if not torch.isfinite(metrics).all():
        raise FloatingPointError(metrics)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("Zero gradient")
    opt.step()
    return metrics.cpu().double().numpy(), float(norm)


def range_goal(data, r):
    if r == 0:
        return data.goal, np.arange(data.n)
    # First intersection of the expert polyline with a 3-D sphere about its start.
    delta = data.states[:, :, :3] - data.x[:, None, :3]
    outside = delta.norm(dim=-1) >= r
    ids = outside.any(1).nonzero().flatten()
    t = outside[ids].long().argmax(1)
    a = delta[ids, t - 1]
    v = delta[ids, t] - a
    b = (a * v).sum(1)
    c = v.square().sum(1)
    s = ((b * b + c * (r * r - a.square().sum(1))).clamp_min(0).sqrt() - b) / c
    goal = data.goal.clone()
    goal[ids] = data.x[ids, :3] + a + s[:, None] * v
    assert ((goal[ids] - data.x[ids, :3]).norm(dim=1) - r).abs().max() < 0.001
    return goal, ids.cpu().numpy()


@torch.inference_mode()
def validate(model, dyn, data):
    model.eval()
    result = {}
    for r in (0, 15, 28, 40):
        goal, ids = range_goal(data, r)
        gen = torch.Generator(device="cuda").manual_seed(716)
        stats = []
        for j in range(0, len(ids), 64):
            batch = ids[j : j + 64]
            state, i = data.inputs(batch)
            f = features(data.x[i], goal[i], data.previous[i], data.condition[i])
            noise = torch.randn((64, 30, 8), generator=gen, device="cuda")
            u, p, _ = model.sample(
                f, data.x[i], data.previous[i], lambda a: dyn(state, a), noise=noise
            )
            dist = (p[:, :, :3] - goal[i, None]).norm(dim=-1)
            hit = torch.where(dist <= 2, torch.arange(1, 31, device="cuda"), 31).amin(1)
            g = u[:, :, 1].rad2deg()
            dg = g.diff(dim=1).abs()
            k = hit.clamp_max(30)
            t = torch.arange(2, 31, device="cuda")[None, :]
            tail = dg.masked_fill((t > k[:, None]) | (t <= k[:, None] - 3), 0).amax(1)
            dv = p[torch.arange(64, device="cuda"), k - 1, 3] - data.x[i, 3]
            stats.append(
                torch.stack(
                    [dist.amin(1), hit, dg[:, 25:].amax(1), tail, g[:, 26:].amax(1), g[:, -1], dv],
                    1,
                )[: len(batch)]
            )
        a = torch.cat(stats).cpu().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError("nonfinite validation")
        good = a[:, 1] <= 30
        result[str(r) if r else "endpoint"] = dict(
            n=len(a),
            hits=int(good.sum()),
            rate=float(good.mean()),
            mean_distance=float(a[:, 0].mean()),
            last4_max_jump_p95_deg=float(np.percentile(a[:, 2], 95)),
            hit_tail_jump_over10=int((good & (a[:, 3] > 10)).sum()),
            hit_speed_delta_m_s=float(a[good, 6].mean()) if good.any() else None,
            last4_above20=int((a[:, 4] > 20).sum()),
            last_gamma_deg=float(a[:, 5].mean()),
        )
    return result


def fit(limit):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    torch.manual_seed(42)
    manifest = DEST / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    assert (
        meta["source"] == sha(SOURCE) and len(meta["train"]) == 168 and len(meta["validation"]) == 6
    )
    config = dict(
        dataset=OUT.name,
        digest=meta["source"],
        window_digest=sha(manifest),
        version=VERSION,
        batch=64,
        shards=168,
        seed=42,
        lr=0.0001,
        initialization="random",
        horizon=30,
        loss_sha=sha(Path(prefix.__file__)),
        smooth=0.1,
        terminal=0.2,
        clearance=0.5,
    )
    config.update(sampling="range_bands", bands=prefix.BANDS, weights=prefix.WEIGHTS)
    model = FixedWingFM().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    dyn = PackedDynamics()
    train = Data(meta["train"])
    val = Data(meta["validation"])
    print(time.ctime(), config, train.n, val.n, flush=True)
    resume = OUT / "resume.pt"
    epoch, skip, totals = 1, 0, np.zeros(6)

    def snapshot():
        save(
            resume,
            dict(
                config=config,
                epoch=epoch,
                skip=skip,
                totals=totals.tolist(),
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )

    def restore():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        assert ck["config"] == config
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        return ck["epoch"], ck["skip"], np.array(ck["totals"])

    if resume.exists():
        epoch, skip, totals = restore()
    while epoch <= limit:
        model.train()
        distribution = prefix.relabel(train, epoch)
        print("sampling", epoch, distribution, flush=True)
        order = np.random.default_rng(42 + epoch).permutation(train.n)
        for begin in range(skip, train.n, 64):
            ids = order[begin : begin + 64]
            metrics, norm = step(model, dyn, train, ids, opt)
            totals += metrics * len(ids)
            skip += len(ids)
            if begin % 6400 == 0 or skip == train.n:
                snapshot()
                print(time.ctime(), epoch, skip, totals / skip, norm, flush=True)
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        scores = validate(model, dyn, val)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        folder = OUT / f"epoch{epoch:02}"
        folder.mkdir(exist_ok=True)
        save(folder / "model.pt", dict(**config, model=model.state_dict(), epoch=epoch))
        write_json(
            folder / "metrics.json",
            dict(
                epoch=epoch,
                sha256=sha(folder / "model.pt"),
                train=dict(
                    zip(
                        ["total", "state", "arrival", "terminal", "clearance", "smooth"],
                        (totals / skip).tolist(),
                    )
                ),
                sampling=distribution,
                validation=scores,
            ),
        )
        print(time.ctime(), "validation", epoch, scores, flush=True)
        epoch, skip, totals = epoch + 1, 0, np.zeros(6)
        snapshot()
    print("training complete", limit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    with (OUT / "fit.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        fit(args.epochs)
