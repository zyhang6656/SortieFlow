import numpy as np
import pytest
from analysis.sortieflow.flight_metrics import intrusion, envelope


def test_between_samples():
    c = np.array([[0.0, 0.0, 0.0]])
    h = np.array([[1.0, 2.0, 3.0]])
    assert intrusion([[-7, 0, 0], [8, 0, 0]], c, h) == pytest.approx(4.0)
    assert intrusion([[-7, 5, 0], [8, 5, 0]], c, h) == 0.0
    assert intrusion([[-7, 0, 7], [8, 0, 7]], c, h) == 0.0
    assert intrusion([[0, 0, 0], [0, 0, 0]], c, h) == 4.0
    assert intrusion([[-5, 4, 0], [4, 7, 0]], c, h) == pytest.approx(0.5)


def test_normalized_maximum():
    limits = dict(
        V=(10, 20),
        h=(0, 120),
        phi=(-50, 50),
        gamma=(-5, 25),
        alpha=(-23, 16),
        beta=(-19, 19),
        nz=(0, 2),
    )
    x = {k: [lo, hi] for k, (lo, hi) in limits.items()}
    assert envelope(x, limits)[1] == 0
    x["phi"] = [53]
    raw, mcv = envelope(x, limits)
    assert raw["phi"] == 3 and mcv == pytest.approx(0.03)
    x["nz"] = [-0.2]
    assert envelope(x, limits)[1] == pytest.approx(0.1)
    del x["nz"]
    with pytest.raises(ValueError):
        envelope(x, limits)
