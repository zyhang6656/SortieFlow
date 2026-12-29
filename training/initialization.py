"""Straight and level trim for flight initialization."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
import jax.numpy as jnp
from dynamics.trim import StraightLevelTrim, straight_level_trim_residual
from control.high_level import TrimSchedule


@lru_cache(maxsize=32)
def training_trim(speed, mass=1.55):
    """Solve the five trim equations with SciPy least squares."""
    if not np.isfinite([speed, mass]).all() or min(speed, mass) <= 0:
        raise ValueError("trim speed and mass must be finite and positive")

    def residual(x):
        return straight_level_trim_residual(
            StraightLevelTrim(float(speed), *map(float, x)), mass_kg=float(mass)
        )

    result = least_squares(
        residual,
        np.array([0.0, 0.0, 0.0, 0.0, 0.3]),
        bounds=([-0.35, -0.53, -0.53, -0.53, 0.0], [0.35, 0.53, 0.53, 0.53, 1.0]),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        diff_step=1e-4,
        max_nfev=100,
    )
    if not result.success or np.linalg.norm(residual(result.x)) > 1e-7:
        raise RuntimeError(f"training trim did not converge: {result.message}")
    return StraightLevelTrim(float(speed), *map(float, result.x))


@lru_cache(maxsize=4)
def training_trim_schedule(mass):
    speeds = (10.0, 12.0, 14.0, 16.0, 18.0, 20.0)
    trims = [training_trim(s, float(mass)) for s in speeds]
    return TrimSchedule(
        jnp.asarray(speeds), *(jnp.asarray([t[i] for t in trims]) for i in (2, 3, 4, 5))
    )
