from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FixedWingPlanningConstraints:
    speed_min_m_s: float = 10.0
    speed_max_m_s: float = 20.0
    accel_min_m_s2: float = -1.5
    accel_max_m_s2: float = 5.0
    roll_max_rad: float = math.radians(50.0)
    flight_path_min_rad: float = math.radians(-5.0)
    flight_path_max_rad: float = math.radians(25.0)
    minimum_turn_radius_m: float = 17.0

    def validate_speed(self, speed_m_s: float) -> bool:
        return self.speed_min_m_s <= speed_m_s <= self.speed_max_m_s


def validate_command_transition(
    previous_speed_m_s: float,
    command_speed_m_s: float,
    dt_s: float,
    constraints: FixedWingPlanningConstraints | None = None,
) -> bool:
    c = constraints or FixedWingPlanningConstraints()
    if dt_s <= 0:
        raise ValueError("dt_s must be positive")
    acceleration = (command_speed_m_s - previous_speed_m_s) / dt_s
    return (
        c.validate_speed(command_speed_m_s) and c.accel_min_m_s2 <= acceleration <= c.accel_max_m_s2
    )
