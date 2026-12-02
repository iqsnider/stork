"""Run the configured controller and write a completed simulation to CSV."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from src.config import TETHER_LEN
from src.inner_loop_controller import ArduPilotFlightController
from src.nonlinear_model import nonlinear_ode, payload_state
from src.simulation_log import DEFAULT_LOG, make_row, write_log


# ---- Edit the experiment here. Waypoints are PAYLOAD XYZ in world metres. ----
WAYPOINTS = np.array([[0, 0, 3], [5, 0, 3]], dtype=float)
# First waypoint sets the initial hover; later waypoints are stationary goals.
# State: drone XYZ, velocity XYZ, Euler angles, body rates, swing angles/rates.
START_STATE = np.r_[WAYPOINTS[0] + [0, 0, TETHER_LEN], np.zeros(13)]
CONTROLLER = "mpc"  # "mpc" or "pd"; add another choice in make_controller().
DURATION = 20.0  # [s], includes settling time at the final waypoint.
DT = 0.005  # [s], plant and inner-loop step.
CONTROL_PERIOD = 0.1  # [s], held outer-loop acceleration command.
MPC_HORIZON = 30
MAX_PAYLOAD_SPEED = 1.0  # [m/s], hard 3D bound for MPC only.
MAX_ACCELERATION = (2.0, 2.0, 3.0)  # [m/s²], command component limits.
WAYPOINT_POSITION_TOLERANCE = 0.05  # [m]
WAYPOINT_SPEED_TOLERANCE = 0.05  # [m/s]
WAYPOINT_SWING_TOLERANCE = 0.02  # [rad] and [rad/s]
OUTPUT_CSV = DEFAULT_LOG
# ---------------------------------------------------------------------------


def make_controller(name=CONTROLLER):
    """Controllers expose period, reset(), compute_acceleration(state, goal_state).

    Both states have 16 entries. Commands are world-frame acceleration without
    gravity. Controllers run at their own period; the runner holds each input.
    """
    if name == "mpc":
        from src.mpc_constraints import MaxAcceleration, MaxPayloadVelocity
        from src.payload_mpc import PayloadStateMPC, payload_mpc_settings

        return PayloadStateMPC(
            payload_mpc_settings(horizon=MPC_HORIZON, period=CONTROL_PERIOD,
                                 integration_dt=DT, delta_input_weights=(0, 0, 0)),
            constraints=[MaxPayloadVelocity(MAX_PAYLOAD_SPEED), MaxAcceleration(MAX_ACCELERATION)],
        )
    if name == "pd":
        from src.outer_loop_controller import StatePDController

        return StatePDController(period=CONTROL_PERIOD, max_acceleration=MAX_ACCELERATION)
    raise ValueError(f"Unknown controller: {name!r}. Choose 'mpc' or 'pd'.")


class Simulation:
    """Controller-independent plant stepping, waypoint selection, and logging."""

    def __init__(self, controller=None, *, controller_name=CONTROLLER,
                 start_state=START_STATE, waypoints=WAYPOINTS, duration=DURATION, dt=DT):
        self.state = np.asarray(start_state, dtype=float).copy()
        self.waypoints = np.asarray(waypoints, dtype=float).copy()
        if self.state.shape != (16,) or not np.isfinite(self.state).all():
            raise ValueError("Initial state must be a finite 16-vector.")
        if (self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3
                or len(self.waypoints) < 2 or not np.isfinite(self.waypoints).all()):
            raise ValueError("Waypoints must contain a start and at least one goal, with shape (N, 3).")
        if not np.isfinite(duration) or duration <= 0 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Duration and physics step must be positive and finite.")
        self.controller = controller if controller is not None else make_controller(controller_name)
        self.controller_name = controller_name if controller is None else type(controller).__name__
        period = self.controller.period
        if (not np.isfinite(period) or period < dt
                or not np.isclose(round(period / dt) * dt, period, rtol=0, atol=1e-10)):
            raise ValueError("Controller period must be a positive integer multiple of the physics step.")
        model = getattr(self.controller, "model", None)
        if model is not None and not np.isclose(model.integration_dt, dt, rtol=0, atol=1e-10):
            raise ValueError("Prediction and simulation integration steps must match.")
        self.inner_loop = model.inner_loop if model is not None else ArduPilotFlightController()
        self.controller.reset()
        self.dt = float(dt)
        self.control_steps = round(period / dt)
        self.steps = int(np.ceil(duration / dt))
        self.step_count = 0
        self.waypoint_index = 1
        self.acceleration = np.zeros(3)
        self.control = np.zeros(4)
        self.speed_limit_enforced = False
        self.speed_limit = MAX_PAYLOAD_SPEED
        # Record the controller's actual bound, including externally supplied MPCs.
        constraints = getattr(self.controller, "constraints", ())
        if constraints:
            from src.mpc_constraints import MaxPayloadVelocity

            limits = [constraint.maximum for constraint in constraints if isinstance(constraint, MaxPayloadVelocity)]
            if limits:
                self.speed_limit_enforced = True
                self.speed_limit = min(limits)
        self.rows = []
        self._record(False, 0.0)

    @property
    def time(self):
        return self.step_count * self.dt

    @property
    def done(self):
        return self.step_count >= self.steps

    @property
    def goal_state(self):
        return np.r_[self.waypoints[self.waypoint_index] + [0, 0, TETHER_LEN], np.zeros(13)]

    @property
    def settled(self):
        position, velocity = payload_state(self.state[None, :])
        return bool(np.linalg.norm(position[0] - self.waypoints[self.waypoint_index]) < WAYPOINT_POSITION_TOLERANCE
                    and np.linalg.norm(velocity[0]) < WAYPOINT_SPEED_TOLERANCE
                    and np.linalg.norm(self.state[3:6]) < WAYPOINT_SPEED_TOLERANCE
                    and np.linalg.norm(self.state[12:14]) < WAYPOINT_SWING_TOLERANCE
                    and np.linalg.norm(self.state[14:16]) < WAYPOINT_SWING_TOLERANCE)

    def _record(self, updated, elapsed):
        self.rows.append(make_row(self.time, self.state, self.waypoints[self.waypoint_index],
                                  self.acceleration, self.control, self.waypoint_index,
                                  updated, elapsed, self.speed_limit, self.speed_limit_enforced,
                                  self.controller_name))

    def step(self):
        if self.done:
            raise StopIteration("Simulation is complete.")
        updated = self.step_count % self.control_steps == 0
        elapsed = 0.0
        if updated:
            if self.waypoint_index < len(self.waypoints) - 1 and self.settled:
                self.waypoint_index += 1
            started = perf_counter()
            acceleration = np.asarray(self.controller.compute_acceleration(self.state, self.goal_state), dtype=float)
            elapsed = perf_counter() - started
            if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
                raise ValueError("Controller must return a finite acceleration three-vector.")
            self.acceleration = acceleration.copy()
        self.control = np.asarray(self.inner_loop.compute_u(self.state, self.acceleration, yaw_s=0.0))
        self.state += self.dt * nonlinear_ode(self.state, self.control)
        if not np.isfinite(self.state).all():
            raise FloatingPointError("Simulation state became non-finite.")
        self.step_count += 1
        self._record(updated, elapsed)

    def run(self):
        while not self.done:
            self.step()
        return self

    def save(self, path=OUTPUT_CSV):
        if not self.done:
            raise ValueError("Complete the simulation before saving its CSV.")
        return write_log(path, self.rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default=CONTROLLER, help="Controller name from make_controller()")
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    args = parser.parse_args(argv)
    print(f"Running {args.duration:g} simulated seconds with {args.controller}...", flush=True)
    sim = Simulation(controller_name=args.controller, duration=args.duration).run()
    path = sim.save(args.output)
    print(f"Saved {len(sim.rows):,} samples to {path}")
    print(f"Final payload XYZ [m]: {payload_state(sim.state[None, :])[0][0]}")
    print(f"Waypoint {sim.waypoint_index}/{len(sim.waypoints) - 1}; settled: {sim.settled}")


if __name__ == "__main__":
    main()
