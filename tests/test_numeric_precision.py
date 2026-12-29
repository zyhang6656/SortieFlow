import subprocess
import sys
from pathlib import Path


def test_fidelity_dynamics_enables_jax_float64_before_array_creation():
    project = Path(__file__).resolve().parents[1]
    code = (
        "import jax; "
        "import dynamics.aero; "
        "import jax.numpy as jnp; "
        "assert jax.config.x64_enabled; "
        "assert str(jnp.asarray(1.0).dtype) == 'float64'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
