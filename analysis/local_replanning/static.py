from analysis.sortieflow.run import measured
from . import experiments_56 as ex
import numpy as np


def main():
    C = ex.OUT.parent / "repeat_static"
    C.mkdir()
    scene = ex.World("static")

    solver = ex.Solver()
    boxes = scene.at(0.0)

    def search(obs, timer):
        return solver.search(solver.world.initial, boxes, observe_batch=obs, score_timer=timer)

    plan = measured(search, boxes, C)
    if plan is None:
        solver.failed("static", "planning_failed", output=C)
    else:
        np.savez_compressed(C / "static_nominal.npz", **plan)
        solver.fly("static", plan, output=C)


if __name__ == "__main__":
    main()
