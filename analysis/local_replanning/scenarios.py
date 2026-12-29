"""World coordinates for the two locked missions."""

import numpy as np

START = np.array([-275.0, 0.0, 50.0])
GOAL = np.array([275.0, 0.0, 50.0])


SEEDS = {"static": 51007, "dynamic": 52008}


class World:
    def at(self, times):
        times = np.asarray(times)
        boxes = np.broadcast_to(self.base, times.shape + self.base.shape).copy()
        if self.kind == "dynamic":
            boxes[..., -3:, 1] += self.amplitude * np.sin(
                self.omega * times[..., None] + self.phase
            )
        return boxes
