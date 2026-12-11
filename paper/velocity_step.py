"""
Velocity step response of the baseline LQR and the MPC on the nonlinear plant, no point cloud
"""
import params
from model import P, nx, nu
from plant import step_plant, hover_state
from controllers import outerloop_baseline_controller, solve_cftoc
from log import save_run

import numpy as np


def reference(t, t_start, speed, t_stop):
    """
    Payload velocity step along x from t_start to t_stop, the position reference is its integral
    """
    v_ref = np.array([speed if t_start <= t < t_stop else 0, 0, 0])
    p_ref = np.array([speed*np.clip(t - t_start, 0, t_stop - t_start), 0, 0])

    return p_ref, v_ref


def sim_velocity_step_lqr(t_start, speed, t_stop):
    """
    Starts hovering with the payload at the origin and tracks the velocity step until T_SETTLE after t_stop
    """
    dt = 1/params.BASELINE_FREQUENCY
    x = hover_state(np.zeros(3))
    t = np.arange(round((t_stop + params.T_SETTLE)/dt) + 1)*dt
    X = np.zeros((len(t), 12))
    P_ref = np.zeros((len(t), 3))
    V_ref = np.zeros((len(t), 3))
    for k in range(len(t)):
        P_ref[k], V_ref[k] = reference(t[k], t_start, speed, t_stop)
    X[0] = x[0:12]
    for k in range(len(t) - 1):
        u = outerloop_baseline_controller(x, P_ref[k], V_ref[k])
        x = step_plant(x, u, dt)
        X[k+1] = x[0:12]

    return t, X, P_ref, V_ref


def sim_velocity_step_mpc(t_start, speed, t_stop):
    """
    Same start and velocity step as the baseline, the MPC runs at MPC_FREQUENCY.
    The horizon reference carries the current reference forward at the reference velocity, same information as the LQR
    """
    N = params.N
    dt_mpc = params.dt_mpc
    x = hover_state(np.zeros(3))
    t = np.arange(round((t_stop + params.T_SETTLE)/dt_mpc) + 1)*dt_mpc
    X = np.zeros((len(t), 12))
    P_ref = np.zeros((len(t), 3))
    V_ref = np.zeros((len(t), 3))
    for k in range(len(t)):
        P_ref[k], V_ref[k] = reference(t[k], t_start, speed, t_stop)
    X[0] = x[0:12]
    u_prev = np.zeros(nu)  # hovering at the start
    for k in range(len(t) - 1):
        p_ref, v_ref = P_ref[k], V_ref[k]
        X_ref = np.zeros((nx, N+1))
        for j in range(N+1):
            p = p_ref + v_ref*j*dt_mpc
            X_ref[:, j] = [p[0], p[1], v_ref[0], v_ref[1], p[0], p[1], p[2], v_ref[0], v_ref[1], v_ref[2]]
        x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]  # 10 state model, drops the drone vertical states
        feas, xOpt, uOpt, JOpt = solve_cftoc(N, params.Q, params.R, P, x0, X_ref, u_prev)
        u_prev = uOpt[:, 0]
        x = step_plant(x, u_prev, dt_mpc)
        X[k+1] = x[0:12]

    return t, X, P_ref, V_ref


def main():
    t_lqr, X_lqr, P_ref_lqr, V_ref_lqr = sim_velocity_step_lqr(params.T_START, params.SPEED, params.T_STOP)
    t_mpc, X_mpc, P_ref_mpc, V_ref_mpc = sim_velocity_step_mpc(params.T_START, params.SPEED, params.T_STOP)

    # save the runs for plot.py
    save_run("velocity_step_lqr", t_lqr, X_lqr, Ref=P_ref_lqr, V_ref=V_ref_lqr)
    save_run("velocity_step_mpc", t_mpc, X_mpc, Ref=P_ref_mpc, V_ref=V_ref_mpc)


if __name__ == "__main__":
    main()
