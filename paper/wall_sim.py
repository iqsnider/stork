"""
Simulate the baseline LQR and MPC controllers flying straight along x into the diagonal wall of synthetic_terrain.py.
Same plant, inner loop, physical constraints and height reference from the closest point as route_sim.py
"""
import params
from model import P, nx, nu
from plant import step_plant, hover_state
from controllers import (height_reference_from_point, outerloop_baseline_controller_w_height_tracking,
                         solve_cftoc_w_height_tracking_and_sphere_constraint)
from synthetic_terrain import WallTerrain
from velocity_step import reference
from log import save_run

import time

import numpy as np
from tqdm import tqdm

# X, C and Ref are logged the same as in route_sim.py, the 10 state model x0 is x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]


def sim_wall_lqr(terrain, t_start, speed, t_stop):
    """
    Starts hovering h_ref above the ground at the origin and flies the velocity step along x with the baseline LQR at
    BASELINE_FREQUENCY until T_SETTLE after t_stop
    """
    dt = 1/params.BASELINE_FREQUENCY
    x = hover_state(np.array([0, 0, params.h_ref]))
    t = np.arange(round((t_stop + params.T_SETTLE)/dt) + 1)*dt
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # payload reference with the height reference
    X[0] = x[0:12]
    for k in tqdm(range(len(t)), desc="LQR"):
        p_ref, v_ref = reference(t[k], t_start, speed, t_stop)
        C[k] = terrain.closest_point(x[6:9])
        z_ref = height_reference_from_point(x[6:9], C[k])
        Ref[k] = [p_ref[0], p_ref[1], z_ref]
        if k == len(t) - 1:
            break
        u = outerloop_baseline_controller_w_height_tracking(x, p_ref, v_ref, z_ref)
        x = step_plant(x, u, dt)
        X[k+1] = x[0:12]

    return t, X, C, Ref


def sim_wall_mpc(terrain, t_start, speed, t_stop):
    """
    Same start and velocity step as the baseline, the MPC runs at MPC_FREQUENCY.
    The horizon reference carries the current reference forward at the reference velocity, as in velocity_step.py
    """
    N = params.N
    dt_mpc = params.dt_mpc
    x = hover_state(np.array([0, 0, params.h_ref]))
    t = np.arange(round((t_stop + params.T_SETTLE)/dt_mpc) + 1)*dt_mpc
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # payload reference with the height reference
    X[0] = x[0:12]
    T_solve = np.zeros(len(t) - 1)  # [s] MPC solve time each step
    u_prev = np.zeros(nu)  # hovering at the start
    for k in tqdm(range(len(t)), desc="MPC"):
        p_ref, v_ref = reference(t[k], t_start, speed, t_stop)
        C[k] = terrain.closest_point(x[6:9])
        z_ref = height_reference_from_point(x[6:9], C[k])
        Ref[k] = [p_ref[0], p_ref[1], z_ref]
        if k == len(t) - 1:
            break
        X_ref = np.zeros((nx, N+1))
        for j in range(N+1):
            p = p_ref + v_ref*j*dt_mpc
            X_ref[:, j] = [p[0], p[1], v_ref[0], v_ref[1], p[0], p[1], p[2], v_ref[0], v_ref[1], v_ref[2]]
        x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]  # 10 state model, drops the drone vertical states
        tic = time.time()
        feas, xOpt, uOpt, JOpt = solve_cftoc_w_height_tracking_and_sphere_constraint(N, params.Q, params.R, P, x0,
                                                                                     X_ref, u_prev, C[k], z_ref)
        T_solve[k] = time.time() - tic
        if not feas:
            print(f"MPC infeasible at t = {t[k]:.1f} s, run stopped")
            return t[:k+1], X[:k+1], C[:k+1], Ref[:k+1], T_solve[:k+1]
        u_prev = uOpt[:, 0]
        x = step_plant(x, u_prev, dt_mpc)
        X[k+1] = x[0:12]

    return t, X, C, Ref, T_solve


def main():
    terrain = WallTerrain()

    t_lqr, X_lqr, C_lqr, Ref_lqr = sim_wall_lqr(terrain, params.T_START, params.SPEED, params.T_STOP)
    t_mpc, X_mpc, C_mpc, Ref_mpc, T_solve_mpc = sim_wall_mpc(terrain, params.T_START, params.SPEED, params.T_STOP)

    # payload distance to the closest point
    d_lqr = np.linalg.norm(X_lqr[:, 6:9] - C_lqr, axis=1)
    d_mpc = np.linalg.norm(X_mpc[:, 6:9] - C_mpc, axis=1)
    print(f"min payload clearance, LQR {d_lqr.min():.3f} m, MPC {d_mpc.min():.3f} m")
    print(f"MPC solve time per step: mean {1000*T_solve_mpc.mean():.1f} ms, max {1000*T_solve_mpc.max():.1f} ms, "
          f"MPC period {1000*params.dt_mpc:.0f} ms")

    # save the runs for plotting
    save_run("wall_lqr", t_lqr, X_lqr, C=C_lqr, Ref=Ref_lqr)
    save_run("wall_mpc", t_mpc, X_mpc, C=C_mpc, Ref=Ref_mpc, T_solve=T_solve_mpc)


if __name__ == "__main__":
    main()
