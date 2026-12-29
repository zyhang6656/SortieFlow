import numpy as np
import pytest

from algorithms.sfc_scp.sas import roundtrip


def test_nearby_gate_behind_aircraft_requires_a_legal_connection():
    empty = dict(centers=np.empty((0, 3)), half_sizes=np.empty((0, 3)), mask=[])
    # One metre away, behind the aircraft. The box leaves no room for a turn.
    with pytest.raises(ValueError, match="sas_open_set_exhausted"):
        roundtrip([0.0, 0.0, 30.0], [-1.0, 0.0, 30.0], 0.0, empty, [40.0, 40.0, 80.0])


def test_coincident_gates_do_not_yield_a_one_point_leg():
    with pytest.raises(ValueError, match="sas_coincident_gates"):
        roundtrip([0.0, 0.0, 30.0], [0.0, 0.0, 30.0], 0.0, {}, [40.0, 40.0, 80.0])
