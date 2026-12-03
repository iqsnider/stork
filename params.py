"""Standalone A-to-B experiment settings. World frame is +Z up."""

from pathlib import Path

import numpy as np


A = np.array([0., 0.])  # Initial payload XY [m].
B = np.array([5., 0.])  # Fixed payload goal XY [m].
PAYLOAD_HEIGHT = 3.0  # World Z [m] at both endpoints, not terrain clearance.
CONTROLLER = "mpc"  # "mpc" or the acceleration-limited "pd" baseline.
T_END = 20.0  # [s], including settling at B.
DT_SIM = 0.005  # [s], plant and inner-loop step.
DT_MPC = 0.1  # [s], outer-loop period for either controller.
N = 30  # MPC horizon intervals.
MAX_PAYLOAD_SPEED = 1.0  # [m/s], hard 3D speed bound for MPC only.
MAX_ACCELERATION = (2.0, 2.0, 3.0)  # [m/s²], component limits.
OUTPUT_CSV = Path("logs/simout.csv")
