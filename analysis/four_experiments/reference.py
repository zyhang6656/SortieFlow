import numpy as np
from analysis.four_experiments import geometry as geo


def reference(plan, method, goal, home, spline=None):
    with np.load(plan) as z:
        if method == "Spline":
            return {
                leg["leg"]: geo.nodes(
                    z[leg["leg"] + "_states"], z[leg["leg"] + "_time_s"], "spline"
                )
                for leg in spline["planning"]["legs"]
                if leg["status"] == "complete"
            }
        if method == "SFC":
            ref = geo.nodes(z["nodes"], z["time"], "sfc")
            split = int(z["gate"])
        else:
            step = 0.1 if method == "FM" else 0.004
            ref = geo.raw(z, "trajectory_", step)
            gate = geo.gates(ref.ticks(), goal, home)["goal_tick"]
            if gate is None:
                return {"outbound": ref}
            split = gate * (1 if method == "FM" else 25)
        return {
            "outbound": ref.subset(slice(None, split + 1)),
            "inbound": ref.subset(slice(split, None)),
        }


def inputs(plan, method, goal, home):
    with np.load(plan) as z:
        if method == "SFC":
            points = z["nodes"][:, :3]
            gate = int(z["gate"])
            return points, gate, z["time"][-1], points[gate], points[-1]
        points = z["trajectory_positions_enu"][::25]
        from algorithms.common.constraints.task_gate import DIM

        gate = int(np.flatnonzero(np.linalg.norm(points[:, :DIM] - goal[:DIM], axis=1) <= 2.0)[0])
        return points, gate, 0.1 * (len(points) - 1), goal, home
