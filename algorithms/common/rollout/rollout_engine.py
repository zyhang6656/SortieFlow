"""Common command and trace interfaces for planner-side flight rollouts."""

from abc import ABC, abstractmethod
import numpy as np


def feature_trace(path):
    return dict(
        positions_enu=path[..., :3],
        airspeed_m_s=path[..., 3],
        flight_path_rad=path[..., 5],
        roll_rad=path[..., 6],
        contact_count=np.zeros(path.shape[:-1], dtype=int),
    )


class CommandRolloutEngine(ABC):
    """State interface shared by the planning and reference dynamics."""

    @abstractmethod
    def initial_state(self, native_state):
        """Convert the full native state to the engine representation."""

    @abstractmethod
    def features(self, state):
        """Return the eight features used for search node identity."""
