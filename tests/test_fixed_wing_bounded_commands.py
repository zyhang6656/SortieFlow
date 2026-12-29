import math

import torch

from algorithms.sortieflow.model import BoundedCommands


def test_neutral_and_inward_at_bounds():
    head = BoundedCommands()
    prev = torch.tensor([10.0, 10.01, 15.0, 19.99, 20.0])
    z = torch.zeros(5, 30, 3)
    u = head(z, prev)
    assert torch.equal(u[..., 2], prev[:, None].expand(-1, 30))
    assert not u[..., :2].count_nonzero()
    z[0, 0, 2], z[-1, 0, 2] = 1.0, -1.0
    u = head(z, prev)
    assert u[0, 0, 2] > 10 and u[-1, 0, 2] < 20
    out = head(-z, prev)
    assert out[0, 0, 2] == 10 and out[-1, 0, 2] == 20


def test_bounds_slew_and_gradients():
    prev = torch.linspace(10, 20, 513)
    z = torch.randn(513, 30, 3, generator=torch.Generator().manual_seed(42))
    z[::2] *= 1000
    z.requires_grad_()
    u = BoundedCommands()(z, prev)
    b, g, v = u.unbind(-1)
    dv = torch.diff(v, dim=1, prepend=prev[:, None])
    assert (b.abs() <= math.radians(50)).all()
    assert ((g >= math.radians(-5)) & (g <= math.radians(25))).all()
    assert ((v >= 10) & (v <= 20)).all()
    assert ((dv >= -0.15) & (dv <= 0.5)).all()
    u.sum().backward()
    assert torch.isfinite(z.grad).all()


def test_sigmoid_equivalence_and_jacobian():
    z = torch.tensor(
        [[[0.1, -0.3, 0.5], [-0.4, 0.7, -0.1]]], dtype=torch.float64, requires_grad=True
    )
    prev = torch.tensor([15.0], dtype=torch.float64)
    head = BoundedCommands()
    u = head(z, prev)
    expected = -5 + 30 * torch.sigmoid(z[..., 1] - math.log(5))
    torch.testing.assert_close(u[..., 1].rad2deg(), expected)
    assert torch.autograd.gradcheck(head, (z, prev))
