"""Run the configured A-to-B experiment and save its arrays as a replayable CSV."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import params
from src.config import TETHER_LEN
from src.inner_loop_controller import ArduPilotFlightController
from src.mpc import MPC
from src.nonlinear_model import nonlinear_ode, payload_state
from src.outer_loop_controller import StatePDController
from src.simulation_log import save_result


def run(*, controller=None, duration=None, start_state=None) -> dict[str, np.ndarray]:
    """Simulate the fixed goal B using params.py; return time-major arrays.

    ``x`` is the full 16-state plant, ``u`` is commanded XYZ acceleration,
    ``actuation`` is thrust/torques, and ``payload`` is payload XYZ/velocity.
    ``goal`` contains the fixed payload XYZ. All arrays include the initial
    sample and every physics step; inputs describe the preceding interval.

    Optional ``start_state`` preserves all measured states, including motion
    and swing. B remains at the configured world height. For captured-height XY
    retargeting, use PayloadWaypointMPC in the separate hover_simulation workflow.
    """
    controller = params.CONTROLLER if controller is None else controller
    duration = params.T_END if duration is None else duration
    dt, period = params.DT_SIM, params.DT_MPC
    if not np.isfinite([duration, dt, period]).all() or min(duration, dt, period) <= 0:
        raise ValueError("Duration and simulation/control periods must be positive and finite.")
    control_steps = round(period / dt)
    if control_steps < 1 or not np.isclose(control_steps * dt, period, rtol=0, atol=1e-10):
        raise ValueError("Controller period must be an integer multiple of the physics step.")

    state = np.r_[params.A, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)]
    if start_state is not None:
        state = np.asarray(start_state, dtype=float).copy()
    x_B = np.r_[params.B, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)]
    for value in (state, x_B):
        if value.shape != (16,) or not np.isfinite(value).all():
            raise ValueError("Initial and goal states must be finite 16-vectors.")

    if controller == "mpc":
        solve = MPC(x_B).solve
    elif controller == "pd":
        pd = StatePDController(period=period, max_acceleration=params.MAX_ACCELERATION)
        solve = lambda x: pd.compute_acceleration(x, x_B)
    else:
        raise ValueError(f"Unknown controller: {controller!r}. Choose 'mpc' or 'pd'.")
    inner_loop = ArduPilotFlightController()

    count = int(np.ceil(duration / dt)) + 1
    result = {
        "t": np.arange(count) * dt,
        "x": np.empty((count, 16)),
        "u": np.zeros((count, 3)),
        "actuation": np.zeros((count, 4)),
        "goal": np.tile(payload_state(x_B[None, :])[0][0], (count, 1)),
        "solve": np.zeros(count),
        "updated": np.zeros(count, dtype=bool),
        "speed_limit": np.full(count, params.MAX_PAYLOAD_SPEED),
        "speed_limit_enforced": np.full(count, controller == "mpc"),
        "controller": np.full(count, controller),
    }
    result["x"][0] = state
    acceleration = np.zeros(3)
    for k in range(count - 1):
        if k % control_steps == 0:
            started = perf_counter()
            acceleration = np.asarray(solve(state), dtype=float)
            result["solve"][k + 1] = perf_counter() - started
            result["updated"][k + 1] = True
            if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
                raise ValueError("Controller must return a finite acceleration three-vector.")
        actuation = np.asarray(inner_loop.compute_u(state, acceleration, yaw_s=0.0))
        state += dt * nonlinear_ode(state, actuation)
        if not np.isfinite(state).all():
            raise FloatingPointError("Simulation state became non-finite.")
        result["x"][k + 1] = state
        result["u"][k + 1] = acceleration
        result["actuation"][k + 1] = actuation
    result["payload"] = np.column_stack(payload_state(result["x"]))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("mpc", "pd"), default=params.CONTROLLER)
    parser.add_argument("--duration", type=float, default=params.T_END)
    parser.add_argument("--output", type=Path, default=params.OUTPUT_CSV)
    args = parser.parse_args(argv)
    print(f"Running {args.duration:g} simulated seconds with {args.controller}...", flush=True)
    result = run(controller=args.controller, duration=args.duration)
    path = save_result(result, args.output)
    print(f"Saved {len(result['t']):,} samples to {path}")
    print(f"Final payload XYZ [m]: {result['payload'][-1, :3]}")
    print(f"Goal error [m]: {np.linalg.norm(result['payload'][-1, :3] - result['goal'][-1]):.6g}; "
          f"payload speed [m/s]: {np.linalg.norm(result['payload'][-1, 3:]):.6g}")


if __name__ == "__main__":
    main()
