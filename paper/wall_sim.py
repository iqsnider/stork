"""
Simulate the baseline LQR and MPC controllers flying along x toward a target behind the diagonal wall of
synthetic_terrain.py. Same plant, inner loop, physical constraints and height reference from the closest point as
route_sim.py. The horizontal reference is not a fixed time trajectory, it is recomputed from the payload position every
controller step, a velocity toward the target that a P law on the distance to it sets and SPEED caps
"""
import params
from model import nx, nu
from plant import step_plant, hover_state
from controllers import (height_reference_from_point, outerloop_baseline_controller_w_height_tracking,
                         solve_cftoc_w_height_tracking_and_sphere_constraint)
from synthetic_terrain import WallTerrain
from terrain import voxel_downsample, prune_shadowed_points, nearest_points, TrackedPoints
from log import save_run

import time

import numpy as np
from tqdm import tqdm

# X and C are logged the same as in route_sim.py, Ref holds the target xy with the height reference and V_ref the
# reference velocity at the payload. The 10 state model x0 is x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]


def target_velocity(p, target, speed):
    """
    Horizontal reference velocity at the payload position p, K_TARGET times the distance to the target capped at speed
    """
    v = params.K_TARGET*(target - p[0:2])
    v_norm = np.linalg.norm(v)
    if v_norm > speed:
        v = v*speed/v_norm

    return v


def target_horizon(p_L, target, speed):
    """
    MPC horizon reference (nx by N+1), the target velocity at the payload position p_L held over the whole horizon, so
    every stage has the same reference. The MPC only tracks velocities horizontally (Q_VEL), the horizontal positions
    are set to the payload position but carry no weight, the height is replaced by the height reference in the MPC
    """
    v = target_velocity(p_L, target, speed)
    X_ref = np.tile(np.array([p_L[0], p_L[1], v[0], v[1], p_L[0], p_L[1], p_L[2], v[0], v[1], 0])[:, None],
                    (1, params.N+1))

    return X_ref


def sim_wall_lqr(terrain, target, t_start, speed, t_end):
    """
    Starts hovering h_ref above the ground at the origin and flies toward the target from t_start with the baseline
    LQR at BASELINE_FREQUENCY until t_end. The position reference is the payload position itself, so the LQR only
    tracks the target velocity and damps the swing horizontally
    """
    dt = 1/params.BASELINE_FREQUENCY
    x = hover_state(np.array([0, 0, params.h_ref]))
    t = np.arange(round(t_end/dt) + 1)*dt
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # target with the height reference
    V_ref = np.zeros((len(t), 3))  # reference velocity at the payload
    X[0] = x[0:12]
    for k in tqdm(range(len(t)), desc="LQR"):
        V_ref[k, 0:2] = target_velocity(x[6:9], target, speed if t[k] >= t_start else 0)
        C[k] = terrain.closest_point(x[6:9])
        z_ref = height_reference_from_point(x[6:9], C[k])
        Ref[k] = [target[0], target[1], z_ref]
        if k == len(t) - 1:
            break
        u = outerloop_baseline_controller_w_height_tracking(x, x[6:9], V_ref[k], z_ref)
        x = step_plant(x, u, dt)
        X[k+1] = x[0:12]

    return t, X, C, Ref, V_ref


def sim_wall_mpc(terrain, target, t_start, speed, t_end):
    """
    Same start and target as the baseline, the MPC runs at MPC_FREQUENCY. The horizon reference is the target velocity at
    the payload position held over the horizon, recomputed every step, and the MPC only tracks it horizontally (Q_VEL).
    The height reference comes from the closest point, the sphere constraint from the N_SPHERE_POINTS closest
    downsampled sensed points that are not behind a closer point's plane, faded in and out over T_FADE
    """
    N = params.N
    x = hover_state(np.array([0, 0, params.h_ref]))
    t = np.arange(round(t_end/params.dt_mpc) + 1)*params.dt_mpc
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # target with the height reference
    V_ref = np.zeros((len(t), 3))  # reference velocity at the payload
    X[0] = x[0:12]
    T_solve = np.zeros(len(t) - 1)  # [s] MPC solve time each step
    u_prev = np.zeros(nu)  # hovering at the start
    tracked = TrackedPoints(params.VOXEL_SIZE, params.T_FADE, params.dt_mpc)  # sphere constraint points across steps
    for k in tqdm(range(len(t)), desc="MPC"):
        X_ref = target_horizon(x[6:9], target, speed if t[k] >= t_start else 0)
        V_ref[k, 0:2] = X_ref[7:9, 0]
        C[k] = terrain.closest_point(x[6:9])
        z_ref = height_reference_from_point(x[6:9], C[k])
        Ref[k] = [target[0], target[1], z_ref]
        if k == len(t) - 1:
            break
        # sensed points downsampled, without the ones behind a closer point's plane, the N_SPHERE_POINTS closest of
        # them make the sphere constraint
        S = voxel_downsample(terrain.sensed_points(x[6:9], params.SENSING_RADIUS), params.VOXEL_SIZE)
        S = prune_shadowed_points(S, x[6:9], params.PRUNE_TOL)
        S = nearest_points(S, x[6:9], params.N_SPHERE_POINTS)
        S, W = tracked.update(S)  # planes fade in and out instead of jumping
        x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]  # 10 state model, drops the drone vertical states
        tic = time.time()
        feas, xOpt, uOpt, JOpt = solve_cftoc_w_height_tracking_and_sphere_constraint(N, params.Q_VEL, params.R, x0,
                                                                                     X_ref, u_prev, S, W, z_ref)
        T_solve[k] = time.time() - tic
        if not feas:
            print(f"MPC infeasible at t = {t[k]:.1f} s, run stopped")
            return t[:k+1], X[:k+1], C[:k+1], Ref[:k+1], V_ref[:k+1], T_solve[:k+1]
        u_prev = uOpt[:, 0]
        x = step_plant(x, u_prev, params.dt_mpc)
        X[k+1] = x[0:12]

    return t, X, C, Ref, V_ref, T_solve


def main():
    terrain = WallTerrain()

    target = params.WALL_TARGET
    t_lqr, X_lqr, C_lqr, Ref_lqr, V_ref_lqr = sim_wall_lqr(terrain, target, params.T_START, params.SPEED,
                                                           params.WALL_T_END)
    t_mpc, X_mpc, C_mpc, Ref_mpc, V_ref_mpc, T_solve_mpc = sim_wall_mpc(terrain, target, params.T_START, params.SPEED,
                                                                        params.WALL_T_END)

    # payload distance to the closest point
    d_lqr = np.linalg.norm(X_lqr[:, 6:9] - C_lqr, axis=1)
    d_mpc = np.linalg.norm(X_mpc[:, 6:9] - C_mpc, axis=1)
    print(f"min payload clearance, LQR {d_lqr.min():.3f} m, MPC {d_mpc.min():.3f} m")
    print(f"MPC solve time per step: mean {1000*T_solve_mpc.mean():.1f} ms, max {1000*T_solve_mpc.max():.1f} ms, "
          f"MPC period {1000*params.dt_mpc:.0f} ms")

    # save the runs for plotting
    save_run("wall_lqr", t_lqr, X_lqr, C=C_lqr, Ref=Ref_lqr, V_ref=V_ref_lqr)
    save_run("wall_mpc", t_mpc, X_mpc, C=C_mpc, Ref=Ref_mpc, V_ref=V_ref_mpc, T_solve=T_solve_mpc)


if __name__ == "__main__":
    main()
