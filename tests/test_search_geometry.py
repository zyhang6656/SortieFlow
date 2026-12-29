import numpy as np
import pytest
from algorithms.common.search.geometry import segments_clear


def boxes(center=(0.0, 0.0, 40.0), half=(10.0, 10.0, 40.0)):
    return dict(centers=np.array([center]), half_sizes=np.array([half]), mask=np.array([True]))


def test_swept_collision_catches_clear_endpoints_with_box_between():
    path = np.array([[-20.0, 0.0, 30.0], [20.0, 0.0, 30.0]])
    assert not segments_clear(path, boxes(), [200, 160, 80], 0.0)
    assert segments_clear(path + [0.0, 30.0, 0.0], boxes(), [200, 160, 80], 0.0)


@pytest.mark.parametrize("z", [np.nan, 3.0, 77.0])
def test_invalid_or_boundary_altitude(z):
    path = np.array([[-20.0, 30.0, 40.0], [20.0, 30.0, z]])
    assert not segments_clear(path, boxes(), [200, 160, 80], 3.0)
