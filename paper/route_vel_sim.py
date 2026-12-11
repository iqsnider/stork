"""
Simulate the velocity tracking MPC of wall_sim.py along the unittest route in the excavation point cloud.
The horizontal reference is a velocity toward the current waypoint at the payload position, held over the horizon and
recomputed every step, the MPC only tracks velocities horizontally (Q_VEL). Once the payload has been within
ARRIVE_RADIUS of a waypoint for T_CORNER the next one becomes the target. The height reference comes from the closest
point of the full cloud, the sphere constraint from the downsampled cloud with the planes faded in and out
"""
import params
from model import nu
from plant import step_plant, hover_state
from controllers import height_reference_from_point, solve_cftoc_w_height_tracking_and_sphere_constraint
from terrain import (read_ply, closest_point, sensed_points, voxel_downsample, prune_shadowed_points, nearest_points,
                     TrackedPoints)
from route import Route, load_waypoints
from route_sim import CLOUD_FILE, ROUTE_FILE
from wall_sim import target_horizon
from log import save_run

import time

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

# X, C and Ref are logged the same as in route_sim.py, Ref holds the current waypoint xy with the height reference and
# V_ref the reference velocity at the payload. The 10 state model x0 is x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]


def sim_route_vel_mpc(route, tree, points, tree_ds, points_ds, t_start, speed):
    """
    Starts hovering at the first waypoint and flies to each waypoint of the plan in turn from t_start, the MPC runs at
    MPC_FREQUENCY until T_SETTLE after the payload has held the last waypoint for T_CORNER, or ROUTE_VEL_T_MAX. tree, points is the full cloud for the closest point, tree_ds, points_ds the downsampled one for the sphere
    constraint
    """
    dt_mpc = params.dt_mpc
    x = hover_state(route.plan[0])
    t = np.arange(round(params.ROUTE_VEL_T_MAX/dt_mpc) + 1)*dt_mpc
    X = np.zeros((len(t), 12))
    C = np.zeros((len(t), 3))  # closest point to the payload
    Ref = np.zeros((len(t), 3))  # current waypoint with the height reference
    V_ref = np.zeros((len(t), 3))  # reference velocity at the payload
    X[0] = x[0:12]
    T_solve = np.zeros(len(t) - 1)  # [s] MPC solve time each step
    u_prev = np.zeros(nu)  # hovering at the start
    tracked = TrackedPoints(params.VOXEL_SIZE, params.T_FADE, dt_mpc)  # sphere constraint points across steps
    i_wp = 1  # index in the plan of the waypoint being flown to
    t_hold = 0  # [s] time the payload has been within ARRIVE_RADIUS of it
    t_done = None  # [s] time the payload finished holding the last waypoint
    for k in tqdm(range(len(t)), desc="MPC"):
        # next waypoint once the payload has held this one for T_CORNER
        target = route.plan[i_wp, 0:2]
        if np.linalg.norm(x[6:8] - target) < params.ARRIVE_RADIUS:
            t_hold += dt_mpc
        else:
            t_hold = 0
        if t_hold >= params.T_CORNER and t_done is None:
            if i_wp < len(route.plan) - 1:
                i_wp += 1
                t_hold = 0
                target = route.plan[i_wp, 0:2]
            else:
                t_done = t[k]

        X_ref = target_horizon(x[6:9], target, speed if t[k] >= t_start else 0)
        V_ref[k, 0:2] = X_ref[7:9, 0]
        C[k] = closest_point(tree, points, x[6:9])
        z_ref = height_reference_from_point(x[6:9], C[k])
        Ref[k] = [target[0], target[1], z_ref]
        if k == len(t) - 1 or (t_done is not None and t[k] >= t_done + params.T_SETTLE):
            break
        # sensed points of the downsampled cloud, without the ones behind a closer point's plane, the N_SPHERE_POINTS
        # closest of them make the sphere constraint
        S = sensed_points(tree_ds, points_ds, x[6:9], params.SENSING_RADIUS)
        S = prune_shadowed_points(S, x[6:9], params.PRUNE_TOL)
        S = nearest_points(S, x[6:9], params.N_SPHERE_POINTS)
        S, W = tracked.update(S)  # planes fade in and out instead of jumping
        x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]]  # 10 state model, drops the drone vertical states
        tic = time.time()
        feas, xOpt, uOpt, JOpt = solve_cftoc_w_height_tracking_and_sphere_constraint(params.N, params.Q_VEL, params.R,
                                                                                     x0, X_ref, u_prev, S, W, z_ref)
        T_solve[k] = time.time() - tic
        if not feas:
            print(f"MPC infeasible at t = {t[k]:.1f} s, run stopped")
            break
        u_prev = uOpt[:, 0]
        x = step_plant(x, u_prev, dt_mpc)
        X[k+1] = x[0:12]
    n = k + 1  # logged steps

    return t[:n], X[:n], C[:n], Ref[:n], V_ref[:n], T_solve[:n-1]


def main():
    # excavation point cloud, the full cloud for the closest point and the downsampled one for the sphere constraint,
    # downsampled once on the world fixed voxel grid instead of every step
    points = read_ply(CLOUD_FILE)
    tree = cKDTree(points)
    points_ds = voxel_downsample(points, params.VOXEL_SIZE)
    tree_ds = cKDTree(points_ds)

    # flight plan, the first N_WAYPOINTS of the unittest route closed back to the first one
    waypoints = load_waypoints(ROUTE_FILE)
    route = Route(waypoints[:params.N_WAYPOINTS])
    print(f"flight plan {len(route.leg_len)} legs, {route.s_wp[-1]:.1f} m")

    t, X, C, Ref, V_ref, T_solve = sim_route_vel_mpc(route, tree, points, tree_ds, points_ds, params.T_START,
                                                     params.SPEED)

    # payload distance to the closest point
    d = np.linalg.norm(X[:, 6:9] - C, axis=1)
    print(f"min payload clearance {d.min():.3f} m, run {t[-1]:.1f} s")
    print(f"MPC solve time per step: mean {1000*T_solve.mean():.1f} ms, max {1000*T_solve.max():.1f} ms, "
          f"MPC period {1000*params.dt_mpc:.0f} ms")

    # save the run for plotting
    save_run("route_vel_mpc", t, X, C=C, Ref=Ref, V_ref=V_ref, T_solve=T_solve)


if __name__ == "__main__":
    main()
