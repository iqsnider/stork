"""
Closed loop test of the terrain following MPC over the excavation point cloud
"""
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

import config
import params
from inner_loop_controller import ArduPilotFlightController
from model import tether_ode
from mpc import TerrainMPC
from terrain import read_ply, ground_height, sense, plane_terrain, field_terrain

import matplotlib.pyplot as plt
import numpy as np

# name: (terrain method, use the AGL cost)
CASES = {
    "plane, tracking cost": ("plane", False),
    "plane, tracking + AGL cost": ("plane", True),
    "field, tracking cost": ("field", False),
    "field, tracking + AGL cost": ("field", True),
}
COLORS = dict(zip(CASES, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))


def rk4(f, x, u, dt):
    """
    One Runge-Kutta 4 step with the input held constant
    """
    k1 = f(x, u)
    k2 = f(x + dt/2*k1, u)
    k3 = f(x + dt/2*k2, u)
    k4 = f(x + dt*k3, u)
    x_next = x + dt/6*(k1 + 2*k2 + 2*k3 + k4)

    return x_next


def run(points, method, use_h_ref):
    """
    Fly the payload from A to B, logged at the MPC rate
    """
    g = config.GRAVITY
    L = config.TETHER_LEN
    stretch = config.MASS_PAYLOAD*g/params.K_T

    p_A = np.array([*params.A, ground_height(points, params.A) + params.AGL])
    p_B = np.array([*params.B, ground_height(points, params.B) + params.AGL])
    x_B = np.concatenate([p_B + [0, 0, L], np.zeros(3), p_B, np.zeros(3)])

    x = np.zeros(18)
    x[0:3] = p_A + [0, 0, L + stretch]
    x[6:9] = p_A

    mpc = TerrainMPC(x_B, use_h_ref, method)
    terrain = plane_terrain if method == "plane" else field_terrain
    ctrl = ArduPilotFlightController()
    steps = round(params.DT_MPC/params.DT_SIM)
    log = {"t": [], "x": [], "u": [], "c": [], "d": [], "agl": [], "solve": []}

    # arrival is horizontal only, the AGL cost holds the payload at its own height over B
    t = 0
    while t < params.T_MAX and (np.linalg.norm(x[6:8] - p_B[:2]) > 0.2 or np.linalg.norm(x[9:12]) > 0.1):
        C = sense(points, x[6:9])
        c, d, T = terrain(C, x[6:9])

        # horizontal acceleration from tilt, inverse of the inner loop small angle map
        a_D = [g*x[13], -g*x[12]]

        tic = time.perf_counter()
        a_des = mpc.solve(np.concatenate([x[:12], a_D]), T)
        log["solve"].append(time.perf_counter() - tic)

        log["t"].append(t)
        log["x"].append(x)
        log["u"].append(a_des)
        log["c"].append(c)
        log["d"].append(d)
        log["agl"].append(x[8] - ground_height(C, x[6:8]))

        for _ in range(steps):
            u = ctrl.compute_u(np.concatenate([x[0:6], x[12:18]]), a_des, 0)
            x = rk4(tether_ode, x, u, params.DT_SIM)
        t += params.DT_MPC

    log = {key: np.array(val) for key, val in log.items()}

    return log


def main():
    points = read_ply(REPO_ROOT / "data/excavation/excavation.ply")[::10]
    logs = {}
    for name, (method, use_h_ref) in CASES.items():
        log = run(points, method, use_h_ref)
        logs[name] = log
        X = log["x"]
        print(f"{name}: {log['t'][-1]:.1f} s, "
              f"max payload speed {np.linalg.norm(X[:, 9:12], axis=1).max():.2f} m/s, "
              f"min clearance d {log['d'].min():.2f} m, "
              f"mean AGL {log['agl'].mean():.2f} m, "
              f"mean solve {1000*log['solve'].mean():.0f} ms")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    path = np.abs(points[:, 1] - params.A[1]) < 0.5
    ax[0, 0].scatter(points[path, 0], points[path, 2], s=1, color="gray", label="terrain")
    for name, log in logs.items():
        X = log["x"]
        swing = np.degrees(np.arctan2(np.linalg.norm(X[:, 6:8] - X[:, 0:2], axis=1), X[:, 2] - X[:, 8]))
        ax[0, 0].plot(X[:, 6], X[:, 8], color=COLORS[name], label=f"payload, {name}")
        ax[0, 0].plot(X[:, 0], X[:, 2], "--", color=COLORS[name], label=f"drone, {name}")
        ax[0, 1].plot(log["t"], log["agl"], color=COLORS[name], label=name)
        ax[1, 0].plot(log["t"], np.linalg.norm(X[:, 9:12], axis=1), color=COLORS[name], label=name)
        ax[1, 1].plot(log["t"], swing, color=COLORS[name], label=name)

    ax[0, 1].axhline(params.H_REF + params.H_B, color="black", linestyle=":", label="AGL target")
    ax[1, 0].axhline(params.V_MAX, color="black", linestyle=":", label="v_max")

    ax[0, 0].set(xlabel="x [m]", ylabel="z [m]", title="side profile along the path")
    ax[0, 1].set(xlabel="t [s]", ylabel="payload AGL [m]")
    ax[1, 0].set(xlabel="t [s]", ylabel="payload speed [m/s]")
    ax[1, 1].set(xlabel="t [s]", ylabel="cable swing [deg]")
    for a in ax.flat:
        a.grid(True)
        a.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
