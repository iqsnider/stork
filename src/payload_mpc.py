"""Receding-horizon payload XY transfers at a captured, fixed world height."""

from dataclasses import replace

import casadi as ca
import numpy as np

from .config import TETHER_LEN
from .mpc_controller import MPCSettings, NonlinearMPC
from .nonlinear_model import payload_state


def payload_mpc_settings(**overrides) -> MPCSettings:
    """Payload output weights; swing penalties encourage settling without capping it."""
    return replace(MPCSettings(
        horizon=40,
        # Position/velocity below refer to the payload, not the drone.
        state_weights=(20, 20, 40, 15, 15, 10, 0.2, 0.2, 0.1, 0.02, 0.02, 0.02, 0.5, 0.5, 0.5, 0.5),
        terminal_state_weights=(30, 30, 50, 20, 20, 15, 0.2, 0.2, 0.1, 0.05, 0.05, 0.05, 20, 20, 10, 10),
        terminal_weight=2,
    ), **overrides)


class PayloadWaypointMPC(NonlinearMPC):
    """Track payload motion using the full measured drone/load initial state.

    ``set_payload_goal(state, xy)`` captures payload Z once per command. Each
    solve creates a local acceleration-limited payload reference from measured
    payload position/velocity toward that goal. The nonlinear optimization then
    plans the drone acceleration needed to move and settle the payload.

    Cruise speed is a desired XY reference speed, not a hard constraint. Existing
    hard dynamics/input constraints still apply. There is no map access, route
    search, obstacle avoidance, or terrain following here. Until a payload goal
    is set, ``compute_acceleration`` holds the payload below the supplied drone
    hover target. The low-level ``solve`` API uses payload XYZ/velocity in the
    first six reference components; the actual state remains the plant's 16-vector.
    """

    def __init__(self, settings=None, constraints=None, model=None, cruise_speed=1.0) -> None:
        self.cruise_speed = cruise_speed
        super().__init__(settings if settings is not None else payload_mpc_settings(), constraints, model)

    @property
    def cruise_speed(self) -> float:
        return self._cruise_speed

    @cruise_speed.setter
    def cruise_speed(self, value) -> None:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Desired payload cruise speed must be positive and finite.")
        self._cruise_speed = float(value)

    def reset(self) -> None:
        super().reset()
        self._payload_goal = None

    @property
    def payload_goal(self) -> np.ndarray | None:
        return None if self._payload_goal is None else self._payload_goal.copy()

    def set_payload_goal(self, state, xy) -> None:
        state, xy = np.asarray(state, dtype=float), np.asarray(xy, dtype=float)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Payload goals require a finite full 16-state estimate.")
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Payload goal must be a finite XY pair.")
        position = payload_state(state[None, :])[0][0]
        self._payload_goal = np.array([xy[0], xy[1], position[2]])
        # Keep the applied input/history; retargeting never resets the plant or the solver.

    def clear_payload_goal(self) -> None:
        self._payload_goal = None

    def _tracking_error(self, state, reference):
        return ca.vertcat(self.model.payload_position(state) - reference[:3],
                          self.model.payload_velocity(state) - reference[3:6],
                          state[6:] - reference[6:])

    def payload_reference(self, state) -> np.ndarray:
        """Rebuild a local reference from the current payload state at every solve.

        XY reference acceleration is limited to 0.5 m/s². Desired speed tapers
        inside a 1.5-second approach distance. These shape a soft reference; the
        optimizer uses the actual nonlinear model and may depart from it.
        """
        if self._payload_goal is None:
            raise ValueError("Set a payload goal before requesting a transfer reference.")
        position, velocity = (values[0].copy() for values in payload_state(np.asarray(state)[None, :]))
        reference = np.zeros((self.settings.horizon + 1, 16))
        reference[:, 2] = self._payload_goal[2]
        reference[0, :6] = np.r_[position, velocity]
        for k in range(1, len(reference)):
            displacement = self._payload_goal[:2] - position[:2]
            distance = np.linalg.norm(displacement)
            desired_velocity = displacement * min(1 / 1.5, self.cruise_speed / max(distance, 1e-12))
            change = desired_velocity - velocity[:2]
            change *= min(1, 0.5 * self.period / max(np.linalg.norm(change), 1e-12))
            position[:2] += self.period * (velocity[:2] + 0.5 * change)
            velocity[:2] += change
            reference[k, :2] = position[:2]
            reference[k, 3:5] = velocity[:2]
        return reference

    def compute_acceleration(self, state, target) -> np.ndarray:
        if self._payload_goal is None:
            reference = np.asarray(target, dtype=float) - [0, 0, TETHER_LEN]
        else:
            reference = self.payload_reference(state)
        return self.solve(state, reference).acceleration


class PayloadStateMPC(PayloadWaypointMPC):
    """Track a fixed full 16-state goal without generating a moving reference."""

    def compute_acceleration(self, state, target) -> np.ndarray:
        reference = np.asarray(target, dtype=float).copy()
        if reference.shape != (16,) or not np.isfinite(reference).all():
            raise ValueError("PayloadStateMPC requires a finite 16-state goal.")
        reference[:3], reference[3:6] = (value[0] for value in payload_state(reference[None, :]))
        return self.solve(state, reference).acceleration
