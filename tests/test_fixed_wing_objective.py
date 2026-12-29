import numpy as np
import torch
from algorithms.sortieflow.objective import sample, components, masked_target, BANDS


def test_strata_reproducible_covered_and_nearest():
    distances = np.linspace(1.05, 1.75, 1000)[:, None] * np.arange(1, 31)
    band, d, k = sample(distances, 1)
    assert np.array_equal(np.bincount(band), [300, 350, 350])
    assert np.all(d <= distances.max(1))
    assert np.array_equal(k, abs(distances - d[:, None]).argmin(1) + 1)
    lo, hi = np.array(BANDS)[band].T
    actual = distances[np.arange(len(k)), k - 1]
    assert ((actual >= lo) & (actual <= hi)).all()
    assert np.array_equal(sample(distances, 1)[2], k)
    assert not np.array_equal(sample(distances, 2)[2], k)


def test_ignored_suffix_and_terminal():
    k = torch.tensor([1, 10, 22, 30])
    p = torch.randn(4, 30, 8, dtype=torch.double, requires_grad=True)
    x = torch.zeros_like(p[:, 0])
    target = torch.randn_like(p)
    goal = torch.zeros_like(x[:, :3])
    boxes = torch.zeros(4, 1, 7, dtype=torch.double)
    boxes[:, :, 6] = 1
    u = torch.randn(4, 30, 3, dtype=torch.double, requires_grad=True)
    loss, stats = components(p, x, target, goal, boxes, u, k)
    loss.backward()
    tail = torch.arange(30)[None, :] >= k[:, None]
    assert not p.grad[tail].any() and not u.grad[tail].any()
    assert torch.all(p.grad[torch.arange(4), k - 1, 5] != 0)
    assert not masked_target(target, k)[tail].any()
    p2 = p.detach().clone()
    p2[tail] = 0
    torch.testing.assert_close(components(p2, x, target, goal, boxes, u, k)[1], stats)
