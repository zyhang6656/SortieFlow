"""Render figures from recorded trajectories and metrics."""

import subprocess
import sys

MODULES = ("trajectory_views", "performance", "flight_histories", "turn_snapshots", "mission_views")


def build():
    for module in MODULES:
        print("Rendering", module, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", f"analysis.sortieflow.plotting.{module}"], check=True
        )


if __name__ == "__main__":
    build()
