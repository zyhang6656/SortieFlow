"""Capture command prediction in a CUDA graph for each search."""
import time
import warnings

import numpy as np
import torch
from .model import FM_ODE_STEPS


class CommandPredictor:
    """Owned by one search and used serially on its inference stream."""

    def __init__(self, model):
        self.model = model
        self.graph = None
        self.disabled = False

    def commands(self, engine, state, features, start, previous, *, steps=FM_ODE_STEPS):
        """Return only physical commands. The search runs the final simulation."""
        self.rollout_s = 0.
        def rollout(cmd):
            u = cmd.double().cpu().numpy()
            tic = time.perf_counter()
            path = np.asarray(engine.rollout(state, u))
            self.rollout_s += time.perf_counter() - tic
            return torch.as_tensor(engine.features(path[:, 1:]), device=features.device,
                                   dtype=features.dtype)

        cmd = self.model.sample(features, start, previous, rollout, steps=steps,
                                commands_only=True, predict=self)
        return cmd.double().cpu().numpy()

    def _capture(self, args):
        self.inputs = tuple(a.clone() for a in args)
        self.stream = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(self.stream)
        with torch.cuda.stream(warmup):
            for _ in range(4):
                self.model(*self.inputs)
        self.stream.wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup):
            self.output = self.model(*self.inputs)
        self.graph = graph
        self.checks = FM_ODE_STEPS

    def __call__(self, *args):
        if (self.disabled or not args[0].is_cuda or self.model.training
                or not torch.is_inference_mode_enabled()):
            return self.model(*args)

        with torch.cuda.device(args[0].device):
            try:
                if self.graph is None:
                    self._capture(args)
                if (torch.cuda.current_stream() != self.stream or
                        any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                            for a, b in zip(args, self.inputs, strict=True))):
                    return self.model(*args)
                for dest, source in zip(self.inputs, args):
                    dest.copy_(source)
                self.graph.replay()
                if self.checks:
                    # Check each flow time during the untimed search warmup.
                    torch.testing.assert_close(self.output, self.model(*args), atol=0, rtol=0)
                    self.checks -= 1
                # A subsequent replay overwrites the captured output.
                return self.output.clone()
            except (RuntimeError, AssertionError) as exc:
                self.graph = None
                self.disabled = True
                warnings.warn(f"FM CUDA graph unavailable, using eager inference: {exc}",
                              RuntimeWarning, stacklevel=2)
                return self.model(*args)
