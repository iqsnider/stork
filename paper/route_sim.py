"""
Simulate the baseline LQR and MPC controllers along the unittest route in the excavation point cloud.
Same plant, inner loop and physical constraints as the velocity step, with the height reference from the closest point
"""
import params
from model import nu
from plant import step_plant, hover_state
from controllers import (height_reference_from_point, outerloop_baseline_controller_w_height_tracking,
                         solve_cftoc_w_height_tracking_and_sphere_constraint)
from terrain import read_ply, closest_point, sensed_points, voxel_downsample, prune_shadowed_points, nearest_points, TrackedPoints
from route import Route, load_waypoints
from log import REPO_ROOT, save_run

import time

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

CLOUD_FILE = REPO_ROOT / "data/excavation/excavation.ply"
ROUTE_FILE = REPO_ROOT / "notebooks/route_unittest.json"

# State arrays
#
# x, the 18 state plant that the simulation integrates (plant.nonlinear_thrust_ode), world frame, z up
#   index   state                          units
#   0:3     p_D = [x, y, z]                [m]      drone position
#   3:6     v_D = [vx, vy, vz]             [m/s]    drone velocity
#   6:9     p_L = [x, y, z]                [m]      payload position
#   9:12    v_L = [vx, vy, vz]             [m/s]    payload velocity
#   12:15   [phi, theta, psi]              [rad]    drone roll, pitch, yaw
#   15:18   [p, q, r]                      [rad/s]  drone body angular rates
#
# X, the log of each run, one row per controller step holding x[0:12] = [p_D, v_D, p_L, v_L],
# so X[:, 6:9] is the payload path and X[:, 0:3] the drone path, saved with the closest point C and the reference Ref
# to logs/paper/route_lqr.csv and route_mpc.csv (log.py)
#
# x0, the 10 state model that the MPC and LQR use (model.A), x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]
#   index   state                          from x
#   0, 1    p_D1, p_D2   drone x, y        x[0], x[1]
#   2, 3    v_D1, v_D2   drone vx, vy      x[3], x[4]
#   4:7     p_L1..p_L3   payload x, y, z   x[6:9]
#   7:10    v_L1..v_L3   payload vx,vy,vz  x[9:12]
# the drone z and vz (x[2], x[5]) are dropped since the tether ties them to the payload


def sim_route_lqr(route, tree, points, t_start, speed):
    """
    Flies the route with the baseline LQR at BASELINE_FREQUENCY until T_SETTLE after the end of the route
    """
    dt = 1/params.BASELINE_FREQUENCY
    x = hover_state(route.plan[0])
    t_end = (t_start + route.s_wp[-1]/speed + len(route.leg_len)*(params.T_WAIT + params.T_CORNER)
             + params.T_SETTLE)
    t = np.arange(round(t_end/dt) + 1)*dt
    s, t_hold = 0, 0  # reference distance along the route and time held at a corner
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # payload reference with the height reference
    X[0] = x[0:12]
    for k in tqdm(range(len(t) - 1), desc="LQR"):
        p_ref, v_ref, s, t_hold = route.reference(s, t_hold, t[k], t_start, speed, x[6:9], dt)
        c_t = closest_point(tree, points, x[6:9])
        C[k] = c_t
        z_ref = height_reference_from_point(x[6:9], c_t)
        Ref[k] = [p_ref[0], p_ref[1], z_ref]
        u = outerloop_baseline_controller_w_height_tracking(x, p_ref, v_ref, z_ref)
        x = step_plant(x, u, dt)
        X[k+1] = x[0:12]
    C[-1] = closest_point(tree, points, x[6:9])
    p_ref = route.reference(s, t_hold, t[-1], t_start, speed, x[6:9], dt)[0]
    Ref[-1] = [p_ref[0], p_ref[1], height_reference_from_point(x[6:9], C[-1])]

    return t, X, C, Ref


def sim_route_mpc(route, tree, points, t_start, speed):
    """
    Same start and route as the baseline, the MPC runs at MPC_FREQUENCY.
    The horizon reference follows the route ahead and stops at the next corner, so the MPC sees the corners and the end.
    The height reference comes from the closest point, the sphere constraint from the N_SPHERE_POINTS closest
    downsampled sensed points that are not behind a closer point's plane, faded in and out over T_FADE
    """
    dt_mpc = params.dt_mpc
    x = hover_state(route.plan[0])
    t_end = (t_start + route.s_wp[-1]/speed + len(route.leg_len)*(params.T_WAIT + params.T_CORNER)
             + params.T_SETTLE)
    t = np.arange(round(t_end/dt_mpc) + 1)*dt_mpc
    s, t_hold = 0, 0  # reference distance along the route and time held at a corner
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # payload reference with the height reference
    X[0] = x[0:12]
    T_solve = np.zeros(len(t) - 1)  # [s] MPC solve time each step
    u_prev = np.zeros(nu)  # hovering at the start
    tracked = TrackedPoints(params.VOXEL_SIZE, params.T_FADE, params.dt_mpc)  # sphere constraint points across steps
    for k in tqdm(range(len(t) - 1), desc="MPC"):
        s_now = s  # reference distance along the route this step, route.reference returns the next one
        p_ref, v_ref, s, t_hold = route.reference(s, t_hold, t[k], t_start, speed, x[6:9], dt_mpc)
        X_ref = route.horizon(s_now, p_ref, v_ref, speed)
        c_t = closest_point(tree, points, x[6:9])
        C[k] = c_t
        z_ref = height_reference_from_point(x[6:9], c_t)
        Ref[k] = [p_ref[0], p_ref[1], z_ref]
        # sensed points downsampled, without the ones behind a closer point's plane, the N_SPHERE_POINTS closest of
        # them make the sphere constraint
        S = voxel_downsample(sensed_points(tree, points, x[6:9], params.SENSING_RADIUS), params.VOXEL_SIZE)
        S = prune_shadowed_points(S, x[6:9], params.PRUNE_TOL)
        S = nearest_points(S, x[6:9], params.N_SPHERE_POINTS)
        S, W = tracked.update(S)  # planes fade in and out instead of jumping
        x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]  # 10 state model, drops the drone vertical states
        tic = time.time()
        feas, xOpt, uOpt, JOpt = solve_cftoc_w_height_tracking_and_sphere_constraint(params.N, params.Q, params.R,
                                                                                     x0, X_ref, u_prev, S, W, z_ref)
        T_solve[k] = time.time() - tic
        if not feas:
            print(f"MPC infeasible at t = {t[k]:.1f} s, run stopped")
            return t[:k+1], X[:k+1], C[:k+1], Ref[:k+1], T_solve[:k+1]
        u_prev = uOpt[:, 0]
        x = step_plant(x, u_prev, dt_mpc)
        X[k+1] = x[0:12]
    C[-1] = closest_point(tree, points, x[6:9])
    p_ref = route.reference(s, t_hold, t[-1], t_start, speed, x[6:9], dt_mpc)[0]
    Ref[-1] = [p_ref[0], p_ref[1], height_reference_from_point(x[6:9], C[-1])]

    return t, X, C, Ref, T_solve


def main():
    # excavation point cloud, the full cloud with no downsampling
    points = read_ply(CLOUD_FILE)
    # KD-tree of the cloud, built once so each lidar query only visits nearby points
    tree = cKDTree(points)

    # flight plan, the first N_WAYPOINTS of the unittest route closed back to the first one
    waypoints = load_waypoints(ROUTE_FILE)
    route = Route(waypoints[:params.N_WAYPOINTS])
    print(f"flight plan {len(route.leg_len)} legs, {route.s_wp[-1]:.1f} m")

    t_lqr, X_lqr, C_lqr, Ref_lqr = sim_route_lqr(route, tree, points, params.T_START, params.SPEED)
    t_mpc, X_mpc, C_mpc, Ref_mpc, T_solve_mpc = sim_route_mpc(route, tree, points, params.T_START, params.SPEED)

    # payload distance to the closest point
    d_lqr = np.linalg.norm(X_lqr[:, 6:9] - C_lqr, axis=1)
    d_mpc = np.linalg.norm(X_mpc[:, 6:9] - C_mpc, axis=1)
    print(f"min payload clearance, LQR {d_lqr.min():.3f} m, MPC {d_mpc.min():.3f} m")
    print(f"MPC solve time per step: mean {1000*T_solve_mpc.mean():.1f} ms, max {1000*T_solve_mpc.max():.1f} ms, "
          f"MPC period {1000*params.dt_mpc:.0f} ms")

    # save the runs for plot.py and viz.py
    save_run("route_lqr", t_lqr, X_lqr, C=C_lqr, Ref=Ref_lqr)
    save_run("route_mpc", t_mpc, X_mpc, C=C_mpc, Ref=Ref_mpc, T_solve=T_solve_mpc)


if __name__ == "__main__":
    main()
