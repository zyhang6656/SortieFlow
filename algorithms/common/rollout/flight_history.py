"""Recover internal dynamics states from the recorded flight history."""

import numpy as np
from dynamics.direct_100ms import Aircraft100ms
from dynamics.equation_plant import EquationPlane
from training.initialization import training_trim, training_trim_schedule
from interfaces.mjx_adapter import MJXAircraftState


class FlightHistory:
    def __init__(self):
        plane = EquationPlane(0.004, aero_integration="explicit")
        mass = float(np.r_[0.0, np.asarray(plane.parameters.mass)].sum())
        self.model = Aircraft100ms(training_trim_schedule(mass))
        self.trims = np.stack(
            [
                Aircraft100ms.from_native(
                    MJXAircraftState(
                        plane.reset_trimmed(training_trim(float(speed), mass)), np.zeros(3)
                    )
                )
                for speed in range(11, 20)
            ]
        )

    def restore(self, data):
        initial = data["initial"]
        if initial.shape[-1] == self.model.state_size:
            return initial
        leg, tick, flight = (data[k] for k in ("leg", "tick", "flight"))
        warm, commands = data["warm"], data["commands"]
        roots = np.flatnonzero(leg == 0)
        speed = warm[roots, 0, 2]
        if not np.isin(speed, np.arange(11, 20)).all():
            raise ValueError("Unexpected trim speed in FM warm-up")
        # Heading and translation do not affect internal states in still air.
        start = self.trims[speed.astype(int) - 11]
        states = np.empty((len(initial), self.model.state_size), dtype=initial.dtype)
        states[:, :18] = initial
        states[roots, 18:] = np.asarray(self.model.rollout(start, warm[roots]))[:, -1, 18:]
        for i in range(1, int(leg.max()) + 1):
            child = np.flatnonzero(leg == i)
            parent = child - 1
            if (
                np.any(parent < 0)
                or np.any(flight[parent] != flight[child])
                or np.any(leg[parent] != i - 1)
                or np.any(tick[parent] < 1)
                or np.any(tick[parent] > commands.shape[1])
            ):
                raise ValueError("Invalid causal link in FM shard")
            path = np.asarray(self.model.rollout(states[parent], commands[parent]))
            states[child, 18:] = path[np.arange(len(child)), tick[parent], 18:]
        return states
