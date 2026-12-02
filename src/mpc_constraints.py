"""Composable hard constraints for nonlinear MPC predictions."""

from dataclasses import dataclass
from typing import Callable, Protocol

import casadi as ca
import numpy as np

from .mpc_model import AccelerationPredictionModel


class MPCConstraint(Protocol):
    def apply(self, opti: ca.Opti, states: ca.MX, accelerations: ca.MX,
              model: AccelerationPredictionModel) -> None:
        """Add constraints once at construction; columns represent time nodes.

        Custom constraints can create Opti parameters here and update their
        values between solves without rebuilding the optimization problem.
        """
        ...


@dataclass(frozen=True)
class MaxVelocity:
    """Bound the drone's Euclidean speed [m/s], including initial/terminal nodes."""

    maximum: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.maximum) or self.maximum <= 0:
            raise ValueError("Maximum velocity must be positive and finite.")

    def apply(self, opti, states, accelerations, model) -> None:
        opti.subject_to(ca.sum1(states[3:6, :] ** 2).T <= self.maximum**2)


@dataclass(frozen=True)
class MaxPayloadVelocity:
    """Bound payload 3D speed, including swing, at nodes and integration samples.

    With the default model this checks every 5 ms, including the initial state.
    It does not certify continuous-time motion between integration samples.
    """

    maximum: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.maximum) or self.maximum <= 0:
            raise ValueError("Maximum payload velocity must be positive and finite.")

    def apply(self, opti, states, accelerations, model) -> None:
        velocities = model.payload_velocity.map(states.shape[1])(states)
        opti.subject_to(ca.sum1(velocities**2).T <= self.maximum**2)
        for k in range(accelerations.shape[1]):
            intermediate = model.integration_states(states[:, k], accelerations[:, k])[:, :-1]
            if intermediate.shape[1]:
                velocities = model.payload_velocity.map(intermediate.shape[1])(intermediate)
                opti.subject_to(ca.sum1(velocities**2).T <= self.maximum**2)


@dataclass(frozen=True)
class MaxAcceleration:
    """Symmetric component limits [m/s²]; a scalar applies to each axis."""

    maximum: float | tuple[float, float, float]

    def __post_init__(self) -> None:
        limit = np.asarray(self.maximum, dtype=float)
        if limit.shape not in ((), (3,)) or not np.isfinite(limit).all() or np.any(limit <= 0):
            raise ValueError("Maximum acceleration must be a positive scalar or three positive values.")

    def apply(self, opti, states, accelerations, model) -> None:
        limit = np.broadcast_to(self.maximum, (3,))
        bounds = ca.repmat(ca.DM(limit), 1, accelerations.shape[1])
        opti.subject_to(opti.bounded(-ca.vec(bounds), ca.vec(accelerations), ca.vec(bounds)))


@dataclass(frozen=True)
class StateConstraint:
    """Bound a CasADi-compatible function of a state at every shooting node.

    For example, ``StateConstraint(lambda x: x[2], 10, 20)`` bounds altitude.
    The function can return a scalar or column vector; bounds may be infinite.
    """

    expression: Callable
    lower: float | tuple = -np.inf
    upper: float | tuple = np.inf

    def apply(self, opti, states, accelerations, model) -> None:
        lower, upper = np.asarray(self.lower, dtype=float), np.asarray(self.upper, dtype=float)
        if np.isnan(lower).any() or np.isnan(upper).any() or np.any(lower > upper):
            raise ValueError("State constraint bounds must be ordered and cannot contain NaN.")
        for k in range(states.shape[1]):
            opti.subject_to(opti.bounded(ca.DM(lower), self.expression(states[:, k]), ca.DM(upper)))


class PayloadClearance:
    """Minimum payload-centre distance [m] to every supplied world-frame point.

    All points are constrained, which is equivalent to bounding distance to the
    nearest point without a nonsmooth nearest-neighbour operation. Cost scales
    with point count × horizon; supply a suitably sized local obstacle set.
    Include payload radius in ``minimum_distance`` when surface clearance is
    needed. This checks nodes only, not motion between nodes or the cable.

    Each instance belongs to one MPC. ``set_points`` updates the map between
    solves; its point count is fixed after construction (rebuild to resize).
    """

    def __init__(self, points, minimum_distance: float) -> None:
        if not np.isfinite(minimum_distance) or minimum_distance <= 0:
            raise ValueError("Minimum payload distance must be positive and finite.")
        self.minimum_distance = float(minimum_distance)
        self._opti = None
        self._parameter = None
        self._points = self._validate_points(points)

    @staticmethod
    def _validate_points(points) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Obstacle points must be a finite (M, 3) array.")
        return points.copy()

    def set_points(self, points) -> None:
        points = self._validate_points(points)
        if points.shape != self._points.shape:
            raise ValueError("Obstacle point count changed; construct a new MPC for the new map size.")
        self._points = points
        if self._parameter is not None:
            self._opti.set_value(self._parameter, points.T)

    def apply(self, opti, states, accelerations, model) -> None:
        if self._opti is not None:
            raise ValueError("Create a separate PayloadClearance instance for each MPC.")
        self._opti = opti
        count = len(self._points)
        if count == 0:
            return
        self._parameter = opti.parameter(3, count)
        opti.set_value(self._parameter, self._points.T)
        for k in range(states.shape[1]):
            offset = ca.repmat(model.payload_position(states[:, k]), 1, count) - self._parameter
            opti.subject_to(ca.sum1(offset**2).T >= self.minimum_distance**2)
