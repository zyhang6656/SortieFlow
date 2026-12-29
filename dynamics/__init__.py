"""PX4 Gazebo Classic fixed-wing dynamics.

Gazebo Classic uses C++ ``double`` throughout the reference plugins.  The
fidelity path enables JAX x64 by default; the server FP32 benchmark can opt out
before importing this package with ``MJX_ENABLE_X64=0``.
"""

import os

from jax import config as _jax_config

if os.environ.get("MJX_ENABLE_X64", "1") != "0":
    _jax_config.update("jax_enable_x64", True)
