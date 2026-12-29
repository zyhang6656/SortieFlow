"""Numerical environment for the fixed obstacle missions."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    import ctypes

    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), 65535)
from algorithms.common.data.environment import configure_planning_environment, flight_world

configure_planning_environment()
from algorithms.sortieflow.local_replanning import intersects, WEIGHTS, normalized
from algorithms.sortieflow.turn_check import radius_failures
