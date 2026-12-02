"""Fixed-step plant/inner-loop integration with a pluggable acceleration controller."""

import numpy as np

from .inner_loop_controller import ArduPilotFlightController
from .nonlinear_model import nonlinear_ode, payload_state
from .outer_loop_controller import AccelerationController, PositionHoldController
from .perception import RangeLidar


class HoverSimulation:
    def __init__(self, target, dt=0.005, lidar: RangeLidar | None = None,
                 outer_loop: AccelerationController | None = None,
                 inner_loop: ArduPilotFlightController | None = None) -> None:
        self.target = np.asarray(target, dtype=float).copy()
        self.dt = dt
        self.controller = inner_loop if inner_loop is not None else ArduPilotFlightController()
        self.outer_loop = outer_loop if outer_loop is not None else PositionHoldController(period=dt)
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(self.outer_loop.period) or self.outer_loop.period < dt:
            raise ValueError("Control period must be finite and at least one positive physics step.")
        if not np.isclose(round(self.outer_loop.period / dt) * dt, self.outer_loop.period, rtol=0, atol=1e-10):
            raise ValueError("Outer-loop period must be an integer multiple of the physics step.")
        self.lidar = lidar
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros(16)
        self.state[:3] = self.target
        self.time = 0.0
        self.outer_loop.reset()
        self._next_control_time = 0.0
        self.acceleration = np.zeros(3)
        if self.lidar is not None:
            self.lidar.reset()
            self.lidar.update(self.time, self.state[:3])
        self.control = self.compute_control()

    def compute_control(self) -> np.ndarray:
        if self.time + 1e-10 >= self._next_control_time:
            acceleration = np.asarray(self.outer_loop.compute_acceleration(self.state, self.target), dtype=float)
            if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
                raise ValueError("Outer-loop controller must return a finite acceleration three-vector.")
            self.acceleration = acceleration.copy()
            self._next_control_time += self.outer_loop.period
        # Hold acceleration between outer-loop updates; run attitude/rate feedback every step.
        return np.asarray(self.controller.compute_u(self.state, self.acceleration, yaw_s=0.0))

    def step(self) -> None:
        # Forward Euler with the command held for one control interval.
        self.control = self.compute_control()
        self.state = self.state + self.dt * nonlinear_ode(self.state, self.control)
        self.time += self.dt
        if not np.isfinite(self.state).all():
            raise FloatingPointError("Simulation state became non-finite.")
        if self.lidar is not None:
            self.lidar.update(self.time, self.state[:3])

    @property
    def known_points(self) -> np.ndarray:
        """Accumulated Nx3 local-world points available for controller constraints.

        Points are not automatically turned into obstacle constraints.
        """
        if self.lidar is None:
            return np.empty((0, 3), dtype=float)
        return self.lidar.known_points

    def nudge(self) -> None:
        """Apply a small velocity impulse to the drone to exercise position hold."""
        self.state[3:6] += [0.5, -0.3, 0.2]
        self._next_control_time = self.time

    @property
    def supports_payload_goals(self) -> bool:
        return callable(getattr(self.outer_loop, "set_payload_goal", None))

    def set_payload_goal(self, xy, cruise_speed=None) -> None:
        """Execute/retarget from the current state without changing time or knowledge."""
        if not self.supports_payload_goals:
            raise ValueError("Payload waypoints require the payload MPC (--controller mpc).")
        if cruise_speed is not None:
            self.outer_loop.cruise_speed = cruise_speed
        self.outer_loop.set_payload_goal(self.state, xy)
        self._next_control_time = self.time

    def set_hover_target(self, target) -> None:
        """Return to hover control without respawning the drone."""
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Hover target must be a finite XYZ point.")
        if self.supports_payload_goals:
            self.outer_loop.clear_payload_goal()
        self.target[:] = target
        self._next_control_time = self.time

    @property
    def payload_goal(self) -> np.ndarray | None:
        return getattr(self.outer_loop, "payload_goal", None)

    @property
    def payload_velocity(self) -> np.ndarray:
        return payload_state(self.state[None, :])[1][0]

    @property
    def payload_goal_error(self) -> np.ndarray | None:
        goal = self.payload_goal
        return None if goal is None else self.payload_position - goal

    @property
    def payload_settled(self) -> bool:
        """Measured arrival feedback only; this is not a terminal safety guarantee."""
        error = self.payload_goal_error
        return bool(error is not None and np.linalg.norm(error) < 0.1
                    and np.linalg.norm(self.payload_velocity) < 0.05
                    and np.linalg.norm(self.state[3:6]) < 0.05
                    and np.linalg.norm(self.state[12:14]) < 0.02
                    and np.linalg.norm(self.state[14:16]) < 0.02)

    @property
    def payload_position(self) -> np.ndarray:
        return payload_state(self.state[None, :])[0][0]

    @property
    def position_error(self) -> float:
        return float(np.linalg.norm(self.state[:3] - self.target))
