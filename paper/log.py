"""
csv logs of the simulated runs, written by the sim scripts and read by plot.py and viz.py.
One row per controller step, t then x[0:12] = [p_D, v_D, p_L, v_L] of the plant and whichever of the closest point,
reference and MPC solve time the run has
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = REPO_ROOT / "logs/paper"

STATE_COLUMNS = ["drone_x", "drone_y", "drone_z", "drone_vx", "drone_vy", "drone_vz",
                 "payload_x", "payload_y", "payload_z", "payload_vx", "payload_vy", "payload_vz"]
CLOSEST_COLUMNS = ["closest_x", "closest_y", "closest_z"]  # closest cloud point to the payload
REF_COLUMNS = ["ref_x", "ref_y", "ref_z"]  # payload position reference
V_REF_COLUMNS = ["ref_vx", "ref_vy", "ref_vz"]  # payload velocity reference


def save_run(name, t, X, C=None, Ref=None, V_ref=None, T_solve=None):
    """
    Saves the run to LOG_DIR/<name>.csv. T_solve is the MPC solve time per step, empty on the rows past the last solve
    """
    df = pd.DataFrame(np.column_stack([t, X]), columns=["t"] + STATE_COLUMNS)
    if C is not None:
        df[CLOSEST_COLUMNS] = C
    if Ref is not None:
        df[REF_COLUMNS] = Ref
    if V_ref is not None:
        df[V_REF_COLUMNS] = V_ref
    if T_solve is not None:
        df["solve_time"] = np.concatenate([T_solve, np.full(len(t) - len(T_solve), np.nan)])

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"saved {path}")


def load_run(name):
    """
    The run saved as LOG_DIR/<name>.csv, pick columns with STATE_COLUMNS, CLOSEST_COLUMNS, ...
    """
    df = pd.read_csv(LOG_DIR / f"{name}.csv")

    return df
