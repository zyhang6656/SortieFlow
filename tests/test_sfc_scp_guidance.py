import numpy as np
import jax.numpy as jnp
from algorithms.sfc_scp.guidance import guidance


def test_left_and_right_path_offsets_command_correct_bank_sign():
    for sign in [-1, 1]:
        path = jnp.array([[0.0, 0.0, 30.0], [30.0, sign * 15.0, 30.0], [60.0, sign * 30.0, 30.0]])
        command, index = guidance(
            jnp.array([0.0, 0.0, 30.0]), jnp.array([15.0, 0.0, 0.0]), path, jnp.int32(0)
        )
        # Positive FRD bank turns right, hence negative ENU heading change.
        assert sign * float(command[0]) < 0
        assert abs(float(command[0])) <= np.deg2rad(50)


def test_climb_command_saturates_and_progress_never_moves_back():
    path = jnp.array([[0.0, 0.0, 30.0], [30.0, 0.0, 100.0], [60.0, 0.0, 200.0]])
    command, index = guidance(
        jnp.array([35.0, 0.0, 30.0]), jnp.array([15.0, 0.0, 0.0]), path, jnp.int32(1)
    )
    assert 0 < float(command[1]) <= np.deg2rad(25) + 1e-7
    assert int(index) >= 1
