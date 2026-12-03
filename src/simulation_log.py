"""Shared CSV schema. States are simulated truth in world coordinates (+Z up).

Inputs at time t describe the preceding physics step. The initial row has zero
inputs because no command has been applied yet.
"""

import csv
from pathlib import Path

import numpy as np

from .nonlinear_model import payload_state


STATE_COLUMNS = (
    "drone_x_m", "drone_y_m", "drone_z_m",
    "drone_vx_m_s", "drone_vy_m_s", "drone_vz_m_s",
    "roll_rad", "pitch_rad", "yaw_rad",
    "body_p_rad_s", "body_q_rad_s", "body_r_rad_s",
    "swing_x_rad", "swing_y_rad", "swing_rate_x_rad_s", "swing_rate_y_rad_s",
)
PAYLOAD_COLUMNS = ("payload_x_m", "payload_y_m", "payload_z_m",
                   "payload_vx_m_s", "payload_vy_m_s", "payload_vz_m_s")
GOAL_COLUMNS = ("goal_payload_x_m", "goal_payload_y_m", "goal_payload_z_m")
ACCELERATION_COLUMNS = ("command_ax_m_s2", "command_ay_m_s2", "command_az_m_s2")
CONTROL_COLUMNS = ("thrust_N", "torque_x_Nm", "torque_y_Nm", "torque_z_Nm")
CSV_COLUMNS = ("time_s", *STATE_COLUMNS, *PAYLOAD_COLUMNS, *GOAL_COLUMNS,
               *ACCELERATION_COLUMNS, *CONTROL_COLUMNS, "waypoint_index",
               "controller_updated", "controller_time_s", "payload_speed_limit_m_s",
               "payload_speed_limit_enforced", "controller")
DEFAULT_LOG = Path("logs/simout.csv")


def make_row(time_s, state, goal, acceleration, control, waypoint_index,
             controller_updated, controller_time, speed_limit, speed_limit_enforced,
             controller_name):
    position, velocity = payload_state(state[None, :])
    values = (time_s, *state, *position[0], *velocity[0], *goal, *acceleration,
              *control, waypoint_index, int(controller_updated), controller_time,
              speed_limit, int(speed_limit_enforced), controller_name)
    return dict(zip(CSV_COLUMNS, values, strict=True))


def write_log(path, rows) -> Path:
    """Write one completed run, including its initial and final samples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_result(result, path=DEFAULT_LOG) -> Path:
    """Save run() arrays using the existing CSV schema; fixed B is waypoint 1."""
    rows = (make_row(t, result["x"][i], result["goal"][i], result["u"][i],
                     result["actuation"][i], 1, result["updated"][i], result["solve"][i],
                     result["speed_limit"][i], result["speed_limit_enforced"][i],
                     result["controller"][i]) for i, t in enumerate(result["t"]))
    return write_log(path, rows)


def read_log(path):
    """Load named columns and reject malformed/non-monotonic simulation logs."""
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    missing = set(CSV_COLUMNS) - set(data.dtype.names or ())
    if missing:
        raise ValueError(f"Missing simulation CSV columns: {', '.join(sorted(missing))}")
    if not len(data):
        raise ValueError("Simulation CSV has no samples.")
    for name in CSV_COLUMNS[:-1]:
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Non-finite values in {name}.")
    if data["time_s"][0] < 0 or np.any(np.diff(data["time_s"]) <= 0):
        raise ValueError("Simulation times must be nonnegative and strictly increasing.")
    return data


def columns(data, names) -> np.ndarray:
    return np.column_stack([data[name] for name in names])
