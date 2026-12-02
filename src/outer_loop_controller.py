"""Outer-loop contract: world-frame, +Z-up acceleration in m/s² (hover = zero)."""

from typing import Protocol

import numpy as np


class AccelerationController(Protocol):
    period: float

    def compute_acceleration(self, state: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Consume the full 16-state estimate and a drone position target."""
        ...

    def reset(self) -> None:
        """Clear controller history when the simulation is reset."""
        ...


class PositionHoldController:
    """The original PD position hold, implementing the outer-loop contract."""

    def __init__(self, period=0.005) -> None:
        self.period = period

    def compute_acceleration(self, state, target) -> np.ndarray:
        acceleration = (
            np.array([0.6, 0.6, 1.2]) * (target - state[:3])
            - np.array([1.3, 1.3, 1.8]) * state[3:6]
        )
        return np.clip(acceleration, [-2, -2, -3], [2, 2, 3])

    def reset(self) -> None:
        pass


class StatePDController:
    """PD baseline accepting a full goal state; no hard payload-speed guarantee."""

    def __init__(self, period=0.1, max_acceleration=(2, 2, 3)) -> None:
        self.period = period
        self.max_acceleration = np.asarray(max_acceleration, dtype=float)

    def compute_acceleration(self, state, target) -> np.ndarray:
        acceleration = (np.array([0.6, 0.6, 1.2]) * (target[:3] - state[:3])
                        + np.array([1.3, 1.3, 1.8]) * (target[3:6] - state[3:6]))
        return np.clip(acceleration, -self.max_acceleration, self.max_acceleration)

    def reset(self) -> None:
        pass
