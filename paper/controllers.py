"""
Outer loop controllers, the baseline LQR and the MPC, with and without the height reference from the terrain
"""
import params
from model import A_d, B_d, K_baseline, nx, nu

import casadi as ca
import numpy as np


def outerloop_baseline_controller(x, p_L_ref, v_L_ref):
    """
    Outer loop controller for the system using the baseline LQR, no integral action
    10 state feedback, vertical drone position and velocity are not needed
    [p_D1, p_D2, v_D1, v_D2, p_L1, p_L2, p_L3, v_L1, v_L2, v_L3]
    p_L_ref and v_L_ref are the payload references, the drone reference is directly above it moving with it
    """
    # states
    p_D1 = x[0]  # drone position x
    p_D2 = x[1]  # drone position y
    v_D1 = x[3]  # drone velocity x
    v_D2 = x[4]  # drone velocity y
    p_L1 = x[6]  # payload position x
    p_L2 = x[7]  # payload position y
    p_L3 = x[8]  # payload position z
    v_L1 = x[9]  # payload velocity x
    v_L2 = x[10]  # payload velocity y
    v_L3 = x[11]  # payload velocity z

    # state error
    e = np.array([p_D1 - p_L_ref[0],
                  p_D2 - p_L_ref[1],
                  v_D1 - v_L_ref[0],
                  v_D2 - v_L_ref[1],
                  p_L1 - p_L_ref[0],
                  p_L2 - p_L_ref[1],
                  p_L3 - p_L_ref[2],
                  v_L1 - v_L_ref[0],
                  v_L2 - v_L_ref[1],
                  v_L3 - v_L_ref[2]])

    # state feedback
    u = -K_baseline@e

    return u


# MPC with input saturation and acceleration slew limit
def solve_cftoc(N, Q, R, P, x0, X_ref, u_prev):
    """
    CFTOC solved over the prediction horizon N with cost matrices Q,R, and P.
    Tracks the reference trajectory X_ref (nx by N+1) with the input limits and the horizontal acceleration slew limit,
    u_prev is the command applied last step.
    """
    # initialize the optimization problem
    opti = ca.Opti()
    x = opti.variable(nx, N+1)
    u = opti.variable(nu, N)
    opti.set_initial(x, np.tile(x0[:, None], (1, N+1)))  # warm start the states at x0 instead of zero

    # cost
    # terminal cost
    cost = (x[:, N] - X_ref[:, N]).T @ P @ (x[:, N] - X_ref[:, N])
    # stage cost
    for k in range(N):
        cost += (x[:, k] - X_ref[:, k]).T @ Q @ (x[:, k] - X_ref[:, k]) + u[:, k].T @ R @ u[:, k]
    opti.minimize(cost)

    # constraints
    opti.subject_to(x[:, 0] == x0)
    for k in range(N):
        # dynamics
        opti.subject_to(x[:, k+1] == A_d @ x[:, k] + B_d @ u[:, k])
        # input limits
        opti.subject_to(opti.bounded(-params.u_max_h, u[0:2, k], params.u_max_h))
        opti.subject_to(opti.bounded(-params.u_max_z, u[2, k], params.u_max_z))
        # acceleration slew limit, the tilt rate cap only limits the horizontal command
        if k == 0:
            u_last = u_prev[0:2]
        else:
            u_last = u[0:2, k-1]
        opti.subject_to(opti.bounded(-params.ACCEL_RATE_MAX*params.dt_mpc, u[0:2, k] - u_last,
                                     params.ACCEL_RATE_MAX*params.dt_mpc))

    # solve
    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0})
    try:
        sol = opti.solve()
        feas = True
        xOpt = sol.value(x)
        uOpt = sol.value(u)
        JOpt = sol.value(cost)
    except RuntimeError:
        feas = False
        xOpt = None
        uOpt = None
        JOpt = None

    return feas, xOpt, uOpt, JOpt


def height_reference_from_point(p_L, c_t):
    """
    Payload height that puts the payload h_ref from the closest point c_t, held when c_t is to the side of the payload
    """
    d_t = np.linalg.norm(p_L - c_t)
    n_t = (p_L - c_t)/d_t  # unit normal from the closest point to the payload
    if n_t[2] > 0.3:
        z_ref = p_L[2] + (params.h_ref - d_t)/n_t[2]
    else:
        z_ref = p_L[2]

    return z_ref


def outerloop_baseline_controller_w_height_tracking(x, p_L_ref, v_L_ref, z_ref):
    """
    Baseline LQR with the payload height reference z_ref in place of the height in p_L_ref,
    still no knowledge of constraints
    """
    p_L_ref = np.array([p_L_ref[0], p_L_ref[1], z_ref])
    v_L_ref = np.array([v_L_ref[0], v_L_ref[1], 0])
    u = outerloop_baseline_controller(x, p_L_ref, v_L_ref)

    return u


# MPC that uses velocity tracking and position tracking with height reference
def solve_cftoc_w_height_tracking_and_sphere_constraint(N, Q, R, x0, X_ref, u_prev, S, W, z_ref):
    """
    solve_cftoc with the payload height reference z_ref over the horizon, no terminal cost other than the stage cost Q
    on the last state, a penalty on the input change between steps
    and a vertical slew limit, so the commands stay smooth and don't excite the swing.
    Every point s_i in S (M by 3) stays out of the SPHERE_RADIUS sphere around the payload, |p_L - s_i| >= SPHERE_RADIUS.
    That is not convex, so each is replaced by the tangent plane of the sphere around s_i that faces the payload at x0,
    n_i'(p_L - s_i) >= SPHERE_RADIUS with n_i the unit normal from s_i to the payload, which is linear and implies the
    sphere constraint. The planes together bound a convex region around the payload.
    Each plane has its own slack with a quadratic penalty weighted by W_i in [0, 1] (TrackedPoints), so the planes fade
    in and out between MPC steps, and the payload stops where the pull of the reference balances the cost of going
    inside the sphere
    """
    # height reference over the horizon
    X_ref = X_ref.copy()
    X_ref[6] = z_ref
    X_ref[9] = 0

    # tangent planes G p_L >= h, row i is n_i' and h_i = n_i' s_i + SPHERE_RADIUS, n_i the unit normal from s_i to the payload
    G = (x0[4:7] - S)/np.linalg.norm(x0[4:7] - S, axis=1, keepdims=True)
    h = np.sum(G*S, axis=1) + params.SPHERE_RADIUS

    # initialize the optimization problem
    opti = ca.Opti()
    x = opti.variable(nx, N+1)
    u = opti.variable(nu, N)
    eps = opti.variable(len(S), N)  # slack on each plane at each step
    opti.set_initial(x, np.tile(x0[:, None], (1, N+1)))  # warm start the states at x0 instead of zero

    # cost
    # terminal cost, the same as the stage cost
    cost = (x[:, N] - X_ref[:, N]).T @ Q @ (x[:, N] - X_ref[:, N])
    # stage cost
    for k in range(N):
        cost += (x[:, k] - X_ref[:, k]).T @ Q @ (x[:, k] - X_ref[:, k]) + u[:, k].T @ R @ u[:, k]
    # input change penalty, from the command applied last step
    for k in range(N):
        du = u[:, k] - (u_prev if k == 0 else u[:, k-1])
        cost += du.T @ params.R_DELTA @ du
    # slack penalty, quadratic so going deeper into the sphere costs more and balances the reference, each plane
    # weighted by how far it has faded in
    if len(S) > 0:
        cost += params.slack_weight*ca.sum1(ca.DM(W)*ca.sum2(eps**2))
    opti.minimize(cost)

    # constraints
    opti.subject_to(x[:, 0] == x0)
    for k in range(N):
        # dynamics
        opti.subject_to(x[:, k+1] == A_d @ x[:, k] + B_d @ u[:, k])
        # input limits
        opti.subject_to(opti.bounded(-params.u_max_h, u[0:2, k], params.u_max_h))
        opti.subject_to(opti.bounded(-params.u_max_z, u[2, k], params.u_max_z))
        # acceleration slew limit, the tilt rate cap only limits the horizontal command
        if k == 0:
            u_last = u_prev[0:2]
        else:
            u_last = u[0:2, k-1]
        opti.subject_to(opti.bounded(-params.ACCEL_RATE_MAX*params.dt_mpc, u[0:2, k] - u_last,
                                     params.ACCEL_RATE_MAX*params.dt_mpc))
        # vertical slew limit
        u_last_z = u_prev[2] if k == 0 else u[2, k-1]
        opti.subject_to(opti.bounded(-params.ACCEL_RATE_MAX_Z*params.dt_mpc, u[2, k] - u_last_z,
                                     params.ACCEL_RATE_MAX_Z*params.dt_mpc))
        # sphere constraint, the payload stays on the payload side of every tangent plane
        if len(S) > 0:
            opti.subject_to(ca.mtimes(ca.DM(G), x[4:7, k+1]) >= ca.DM(h) - eps[:, k])
    if len(S) > 0:
        opti.subject_to(ca.vec(eps) >= 0)

    # solve
    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0})
    try:
        sol = opti.solve()
        feas = True
        xOpt = sol.value(x)
        uOpt = sol.value(u)
        JOpt = sol.value(cost)
    except RuntimeError:
        feas = False
        xOpt = None
        uOpt = None
        JOpt = None

    return feas, xOpt, uOpt, JOpt
