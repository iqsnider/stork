"""
Plots of the saved runs, run velocity_step.py or route_sim.py first.
    python3 paper/plot.py velocity_step
    python3 paper/plot.py route
    python3 paper/plot.py route_vel
    python3 paper/plot.py wall
    python3 paper/plot.py paper
"""
import params
from log import REPO_ROOT, load_run, STATE_COLUMNS, CLOSEST_COLUMNS
from route import Route, load_waypoints
from route_sim import CLOUD_FILE, ROUTE_FILE
from terrain import read_ply

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

BELOW_RADIUS = 0.25  # [m] horizontal radius around the drone xy that counts as directly below it
SAMPLE_SPACING = 0.1  # [m] drone travel between the cloud samples, keeps the scatter small where the drone is slow
MAX_SAMPLE_POINTS = 50  # most cloud points kept per sample, the full cloud puts millions in the scatter

FIG_DIR = REPO_ROOT / "paper/figures"
# paper figure style, LaTeX text to match the paper, sized for one IEEE column
PAPER_RC = {"text.usetex": True, "font.family": "serif", "font.size": 10, "legend.fontsize": 9, "xtick.labelsize": 9,
            "ytick.labelsize": 9, "lines.linewidth": 1.5}


def plot_velocity_step():
    """
    Payload x position and velocity of both runs against the reference, from velocity_step_lqr.csv and
    velocity_step_mpc.csv. Only the LQR has a position reference, the MPC tracks the velocity reference only
    """
    lqr = load_run("velocity_step_lqr")
    mpc = load_run("velocity_step_mpc")

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(lqr["t"], lqr["payload_x"], color="red", linewidth=2, label="payload LQR")
    axs[0].plot(mpc["t"], mpc["payload_x"], color="blue", linewidth=2, label="payload MPC")
    axs[0].plot(lqr["t"], lqr["ref_x"], color="red", linestyle="--", label="LQR position reference")
    axs[0].set_ylabel("x [m]")
    axs[1].plot(lqr["t"], lqr["payload_vx"], color="red", linewidth=2, label="payload LQR")
    axs[1].plot(mpc["t"], mpc["payload_vx"], color="blue", linewidth=2, label="payload MPC")
    axs[1].plot(lqr["t"], lqr["ref_vx"], color="black", linestyle="--", label="velocity reference")
    axs[1].set_ylabel("v_x [m/s]")
    axs[0].legend()
    axs[1].legend()
    axs[0].set_title("Velocity Step Response")
    axs[1].set_xlabel("t [s]")


def plot_route(runs, title):
    """
    Top view of the route and the payload paths, the payload clearance over the flight, and the side profile of each
    run. runs is a list of (name, run loaded with load_run, color)
    """
    route = Route(load_waypoints(ROUTE_FILE)[:params.N_WAYPOINTS])

    for name, df, color in runs:
        # payload distance to the closest point
        df["clearance"] = np.linalg.norm(df[STATE_COLUMNS[6:9]].to_numpy() - df[CLOSEST_COLUMNS].to_numpy(), axis=1)
        print(f"{name}: {len(df)} steps, t {df['t'].iloc[0]:.1f} to {df['t'].iloc[-1]:.1f} s, "
              f"min payload clearance {df['clearance'].min():.3f} m")
        if "solve_time" in df:
            print(f"{name} solve time per step: mean {1000*df['solve_time'].mean():.1f} ms, "
                  f"max {1000*df['solve_time'].max():.1f} ms, MPC period {1000*params.dt_mpc:.0f} ms")

    # top view of the route and the paths, and the payload clearance over the flight
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    axs[0].plot(route.plan[:, 0], route.plan[:, 1], color="black", linestyle="--", marker="o", label="route")
    for name, df, color in runs:
        axs[0].plot(df["payload_x"], df["payload_y"], color=color, linewidth=2, label=f"payload {name}")
        axs[1].plot(df["t"], df["clearance"], color=color, linewidth=2, label=f"payload {name}")
    axs[0].set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    axs[0].set_aspect("equal")
    axs[0].legend()
    axs[1].axhline(params.h_ref, color="black", linestyle="--", label="height reference")
    axs[1].axhline(params.margin, color="black", linestyle=":", label="sphere margin")
    axs[1].set_xlabel("t [s]")
    axs[1].set_ylabel("distance to terrain [m]")
    axs[1].legend()
    fig.suptitle(title)

    # side profile of each run, the drone and payload heights with the point cloud points directly below the drone,
    # against the horizontal distance the drone has flown
    # the payload hangs behind the drone when it swings, so its height is plotted at the drone's distance, not its own
    points = read_ply(CLOUD_FILE)
    # only the cloud within BELOW_RADIUS of the drone paths, the KD-tree of the full cloud takes seconds to build
    drone_xy = np.vstack([df[["drone_x", "drone_y"]].to_numpy() for name, df, color in runs])
    d_path, _ = cKDTree(drone_xy).query(points[:, 0:2], distance_upper_bound=BELOW_RADIUS, workers=-1)
    points = points[np.isfinite(d_path)]
    tree_xy = cKDTree(points[:, 0:2])  # 2d KD-tree of the cloud xy, built once
    rng = np.random.default_rng(0)  # same subsample every time

    fig, axs = plt.subplots(len(runs), 1, figsize=(14, 4*len(runs)), sharey=True, squeeze=False)
    axs = axs[:, 0]
    for ax, (name, df, color) in zip(axs, runs):
        X_run = df[STATE_COLUMNS].to_numpy()
        # horizontal distance flown by the drone at each logged step
        step_len = np.linalg.norm(np.diff(X_run[:, 0:2], axis=0), axis=1)
        s_drone = np.concatenate([[0], np.cumsum(step_len)])  # [m]

        # cloud points within BELOW_RADIUS of the drone xy, every SAMPLE_SPACING of travel
        s_below = []
        z_below = []
        s_next = 0
        for k in range(len(X_run)):
            if s_drone[k] < s_next:
                continue
            s_next = s_drone[k] + SAMPLE_SPACING
            idx = tree_xy.query_ball_point(X_run[k, 0:2], BELOW_RADIUS)
            if len(idx) > MAX_SAMPLE_POINTS:
                idx = rng.choice(idx, MAX_SAMPLE_POINTS, replace=False)
            s_below.extend([s_drone[k]]*len(idx))
            z_below.extend(points[idx, 2])

        ax.scatter(np.array(s_below), np.array(z_below), s=1, color="gray", label="cloud points below the drone")
        ax.plot(s_drone, X_run[:, 2], color=color, linestyle="--", linewidth=2, label=f"drone {name}")
        ax.plot(s_drone, X_run[:, 8], color=color, linewidth=2, label=f"payload {name}")
        # payload height reference z_ref from the closest point, the one fed to the controller each step
        ax.plot(s_drone, df["ref_z"], color="black", linestyle=":", linewidth=2, label=f"z_ref {name}")
        ax.set_ylabel("z [m]")
        ax.legend()
    axs[-1].set_xlabel("horizontal distance flown by the drone [m]")
    fig.suptitle(f"Side Profile, {title}")


def plot_wall():
    """
    Top view of the wall and the payload paths, the payload clearance over the flight, and the side profile of each run
    in the vertical plane of the flight path y = 0, from wall_lqr.csv and wall_mpc.csv (wall_sim.py)
    """
    runs = [("LQR", load_run("wall_lqr"), "red"), ("MPC", load_run("wall_mpc"), "blue")]

    for name, df, color in runs:
        # payload distance to the closest point
        df["clearance"] = np.linalg.norm(df[STATE_COLUMNS[6:9]].to_numpy() - df[CLOSEST_COLUMNS].to_numpy(), axis=1)
        print(f"{name}: {len(df)} steps, t {df['t'].iloc[0]:.1f} to {df['t'].iloc[-1]:.1f} s, "
              f"min payload clearance {df['clearance'].min():.3f} m at t {df['t'][df['clearance'].idxmin()]:.1f} s")
        if "solve_time" in df:
            print(f"{name} solve time per step: mean {1000*df['solve_time'].mean():.1f} ms, "
                  f"max {1000*df['solve_time'].max():.1f} ms, MPC period {1000*params.dt_mpc:.0f} ms")

    # wall ends in the top view, along the wall from where it crosses the path
    d_wall = np.array([np.cos(params.WALL_ANGLE), np.sin(params.WALL_ANGLE)])
    p_cross = np.array([params.WALL_X_CROSS, 0])
    wall = np.array([p_cross - params.WALL_LEN_BEFORE*d_wall, p_cross + params.WALL_LEN_AFTER*d_wall])

    # top view of the wall and the paths, and the payload clearance over the flight
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    axs[0].plot(wall[:, 0], wall[:, 1], color="black", linewidth=4, label="wall")
    axs[0].plot(runs[0][1]["ref_x"], runs[0][1]["ref_y"], color="black", linestyle="--", label="reference")
    for name, df, color in runs:
        axs[0].plot(df["payload_x"], df["payload_y"], color=color, linewidth=2, label=f"payload {name}")
        axs[1].plot(df["t"], df["clearance"], color=color, linewidth=2, label=f"payload {name}")
    axs[0].set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    axs[0].set_aspect("equal")
    axs[0].legend()
    axs[1].axhline(params.h_ref, color="black", linestyle="--", label="height reference")
    axs[1].axhline(params.SPHERE_RADIUS, color="black", linestyle=":", label="sphere radius")
    axs[1].set_xlabel("t [s]")
    axs[1].set_ylabel("distance to terrain [m]")
    axs[1].legend()
    for ax in axs:
        ax.grid(True)
    fig.suptitle("Diagonal Wall")

    # side profile in the plane of the flight path, the ground and the wall where it crosses the path
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), sharex=True, sharey=True)
    for ax, (name, df, color) in zip(axs, runs):
        ax.axhline(0, color="gray", linewidth=3, label="ground")
        ax.plot([params.WALL_X_CROSS]*2, [0, params.WALL_HEIGHT], color="black", linewidth=4,
                label="wall on the path")
        ax.plot(df["drone_x"], df["drone_z"], color=color, linestyle="--", linewidth=2, label=f"drone {name}")
        ax.plot(df["payload_x"], df["payload_z"], color=color, linewidth=2, label=f"payload {name}")
        # payload height reference z_ref from the closest point, the one fed to the controller each step
        ax.plot(df["payload_x"], df["ref_z"], color="black", linestyle=":", linewidth=2, label=f"z_ref {name}")
        ax.set_ylabel("z [m]")
        ax.grid(True)
        ax.legend()
    axs[1].set_xlabel("x [m]")
    fig.suptitle("Side Profile, Diagonal Wall")


def clearance(df):
    """
    Payload distance to the closest point at each logged step
    """
    return np.linalg.norm(df[STATE_COLUMNS[6:9]].to_numpy() - df[CLOSEST_COLUMNS].to_numpy(), axis=1)


def plot_results(runs):
    """
    The paper results figure FIG_DIR/results.pdf, one row per speed with the velocity step response (payload position
    over velocity), the route payload path and the payload distance to terrain, LQR against MPC.
    runs maps each speed to its runs by name, velocity_step_lqr, velocity_step_mpc, route_lqr and route_vel_mpc.
    The axes are held near the reference so a diverging LQR leaves the plotted range
    """
    route = Route(load_waypoints(ROUTE_FILE)[:params.N_WAYPOINTS])
    plan_min = route.plan[:, 0:2].min(axis=0) - 5  # [m] route path axes, 5 m around the route
    plan_max = route.plan[:, 0:2].max(axis=0) + 5
    FIG_DIR.mkdir(exist_ok=True)

    for speed, r in runs.items():
        print(f"{speed} m/s: min payload clearance, LQR {clearance(r['route_lqr']).min():.3f} m, "
              f"MPC {clearance(r['route_vel_mpc']).min():.3f} m, "
              f"MPC solve time mean {1000*r['route_vel_mpc']['solve_time'].mean():.1f} ms, "
              f"max {1000*r['route_vel_mpc']['solve_time'].max():.1f} ms")

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(7.16, 4.8))  # IEEE text width
        grid = fig.add_gridspec(len(runs), 3, wspace=0.35, hspace=0.45)
        for row, (speed, r) in enumerate(runs.items()):
            step_lqr, step_mpc = r["velocity_step_lqr"], r["velocity_step_mpc"]
            route_lqr, route_mpc = r["route_lqr"], r["route_vel_mpc"]

            # velocity step, payload position over velocity, only the LQR has a position reference
            step = grid[row, 0].subgridspec(2, 1, hspace=0.15)
            ax_p = fig.add_subplot(step[0])
            ax_v = fig.add_subplot(step[1], sharex=ax_p)
            ax_p.plot(step_lqr["t"], step_lqr["payload_x"], color="red", label="LQR")
            ax_p.plot(step_mpc["t"], step_mpc["payload_x"], color="blue", label="MPC")
            ax_p.plot(step_lqr["t"], step_lqr["ref_x"], color="red", linestyle="--", linewidth=1,
                      label="LQR position ref.")
            ax_p.set_ylim(-0.1*step_lqr["ref_x"].max(), 1.2*step_lqr["ref_x"].max())
            ax_p.set_ylabel(r"$p_{L,1}$ [m]")
            ax_p.tick_params(labelbottom=False)
            ax_p.set_title(f"Velocity step, {speed} m/s")
            ax_v.plot(step_lqr["t"], step_lqr["payload_vx"], color="red")
            ax_v.plot(step_mpc["t"], step_mpc["payload_vx"], color="blue")
            ax_v.plot(step_lqr["t"], step_lqr["ref_vx"], color="black", linestyle="--", linewidth=1,
                      label="velocity ref.")
            ax_v.set_ylim(-0.5*speed, 2*speed)
            ax_v.set_ylabel(r"$v_{L,1}$ [m/s]")
            ax_v.set_xlabel(r"$t$ [s]")

            # route payload path, top view
            ax = fig.add_subplot(grid[row, 1])
            ax.plot(route.plan[:, 0], route.plan[:, 1], color="black", linestyle="--", linewidth=1, marker="o",
                    markersize=3, label="route")
            ax.plot(route_lqr["payload_x"], route_lqr["payload_y"], color="red")
            ax.plot(route_mpc["payload_x"], route_mpc["payload_y"], color="blue")
            ax.set_xlim(plan_min[0], plan_max[0])
            ax.set_ylim(plan_min[1], plan_max[1])
            ax.set_aspect("equal")
            ax.set_xlabel(r"$p_{L,1}$ [m]")
            ax.set_ylabel(r"$p_{L,2}$ [m]")
            ax.set_title(f"Route payload path, {speed} m/s")

            # payload distance to terrain over the route
            ax = fig.add_subplot(grid[row, 2])
            ax.plot(route_lqr["t"], clearance(route_lqr), color="red")
            ax.plot(route_mpc["t"], clearance(route_mpc), color="blue")
            ax.axhline(params.h_ref, color="black", linestyle=":", linewidth=1, label=r"$h_\mathrm{ref}$")
            ax.set_ylim(0, 2*params.h_ref)
            ax.set_xlabel(r"$t$ [s]")
            ax.set_ylabel(r"$d_t$ [m]")
            ax.set_title(f"Distance to terrain, {speed} m/s")

        # one legend for the whole figure, from the last row
        handles, labels = [], []
        for a in fig.axes[-4:]:
            h, l = a.get_legend_handles_labels()
            handles += h
            labels += l
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02), frameon=False)
        fig.savefig(FIG_DIR / "results.pdf", bbox_inches="tight")
    print(f"saved {FIG_DIR / 'results.pdf'}")


def plot_wall_results(runs):
    """
    The paper wall figure FIG_DIR/wall.pdf, one column per speed with the top view of the wall and the payload paths
    over the payload distance to terrain, LQR against MPC. runs maps each speed to its runs by name, wall_lqr and
    wall_mpc (wall_sim.py). The top view is held around the wall so a diverging LQR leaves the plotted range
    """
    # wall ends in the top view, along the wall from where it crosses the path
    d_wall = np.array([np.cos(params.WALL_ANGLE), np.sin(params.WALL_ANGLE)])
    p_cross = np.array([params.WALL_X_CROSS, 0])
    wall = np.array([p_cross - params.WALL_LEN_BEFORE*d_wall, p_cross + params.WALL_LEN_AFTER*d_wall])
    FIG_DIR.mkdir(exist_ok=True)

    for speed, r in runs.items():
        print(f"{speed} m/s wall: min payload clearance, LQR {clearance(r['wall_lqr']).min():.3f} m, "
              f"MPC {clearance(r['wall_mpc']).min():.3f} m, MPC run {r['wall_mpc']['t'].iloc[-1]:.1f} s, "
              f"MPC solve time mean {1000*r['wall_mpc']['solve_time'].mean():.1f} ms, "
              f"max {1000*r['wall_mpc']['solve_time'].max():.1f} ms")

    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(2, len(runs), figsize=(3.5, 3.4), height_ratios=[1, 1], squeeze=False)
        for col, (speed, r) in enumerate(runs.items()):
            lqr, mpc = r["wall_lqr"], r["wall_mpc"]

            # top view of the wall, the target and the payload paths
            ax = axs[0, col]
            ax.plot(wall[:, 0], wall[:, 1], color="black", linewidth=3, label="wall")
            ax.plot(*params.WALL_TARGET, color="black", marker="*", markersize=7, linestyle="none", label="target")
            ax.plot(lqr["payload_x"], lqr["payload_y"], color="red", label="LQR")
            ax.plot(mpc["payload_x"], mpc["payload_y"], color="blue", label="MPC")
            ax.set_xlim(-2, 45)
            ax.set_ylim(-12, 12)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$p_{L,1}$ [m]")
            ax.set_title(f"{speed} m/s")

            # payload distance to terrain over the flight
            ax = axs[1, col]
            ax.plot(lqr["t"], clearance(lqr), color="red")
            ax.plot(mpc["t"], clearance(mpc), color="blue")
            ax.axhline(params.h_ref, color="black", linestyle=":", linewidth=1, label=r"$h_\mathrm{ref}$")
            ax.axhline(params.SPHERE_RADIUS, color="black", linestyle="--", linewidth=1, label=r"$r_s$")
            ax.set_ylim(0, 2*params.h_ref)
            ax.set_xlabel(r"$t$ [s]")
        axs[0, 0].set_ylabel(r"$p_{L,2}$ [m]")
        axs[1, 0].set_ylabel(r"$d_t$ [m]")

        handles, labels = [], []
        for a in (axs[0, -1], axs[1, -1]):
            h, l = a.get_legend_handles_labels()
            handles += h
            labels += l
        fig.tight_layout(rect=(0, 0, 1, 0.88))  # room at the top for the legend
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.savefig(FIG_DIR / "wall.pdf", bbox_inches="tight")
    print(f"saved {FIG_DIR / 'wall.pdf'}")


def plot_paper():
    """
    Paper figures from trunk's paper.ipynb, the velocity step response of the LQR and the MPC (velocity_step.py), and
    the route trajectory and distance to terrain of the LQR (route_sim.py) and the velocity tracking MPC
    (route_vel_sim.py), each saved as its own pdf FIG_DIR/<figure>_<controllers>_<SPEED>mps.pdf.
    The LQR tracks a position reference formulated separately from the velocity reference of the MPC, the integral of
    the step and the reference moving along the route.
    The runs must have been simulated at params.SPEED
    """
    step_lqr = load_run("velocity_step_lqr")
    step_mpc = load_run("velocity_step_mpc")
    route_lqr = load_run("route_lqr")
    route_vel_mpc = load_run("route_vel_mpc")
    route = Route(load_waypoints(ROUTE_FILE)[:params.N_WAYPOINTS])
    speed = params.SPEED
    FIG_DIR.mkdir(exist_ok=True)

    d_lqr = clearance(route_lqr)
    d_vel_mpc = clearance(route_vel_mpc)
    print(f"{speed} m/s: min payload clearance, LQR {d_lqr.min():.3f} m, MPC {d_vel_mpc.min():.3f} m, "
          f"MPC solve time mean {1000*route_vel_mpc['solve_time'].mean():.1f} ms, "
          f"max {1000*route_vel_mpc['solve_time'].max():.1f} ms")

    with plt.rc_context(PAPER_RC):
        # velocity step response
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
        axs[0].plot(step_lqr["t"], step_lqr["payload_x"], color="red", label="LQR")
        axs[0].plot(step_mpc["t"], step_mpc["payload_x"], color="blue", label="MPC")
        axs[0].plot(step_lqr["t"], step_lqr["ref_x"], color="red", linestyle="--", label="LQR position ref.")
        axs[0].set_ylabel(r"$p_{L,1}$ [m]")
        axs[0].legend(loc="upper left")
        axs[1].plot(step_lqr["t"], step_lqr["payload_vx"], color="red")
        axs[1].plot(step_mpc["t"], step_mpc["payload_vx"], color="blue")
        axs[1].plot(step_lqr["t"], step_lqr["ref_vx"], color="black", linestyle="--", label="velocity ref.")
        axs[1].set_ylabel(r"$v_{L,1}$ [m/s]")
        axs[1].legend(loc="upper right")
        axs[1].set_xlabel(r"$t$ [s]")
        axs[0].set_title(f"Velocity Step Response, LQR vs MPC, {speed} m/s")
        fig.savefig(FIG_DIR / f"velocity_step_response_lqr_mpc_{speed}mps.pdf", bbox_inches="tight")

        # route trajectory, top view
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.plot(route.plan[:, 0], route.plan[:, 1], color="black", linestyle="--", marker="o", label="route")
        ax.plot(route_lqr["payload_x"], route_lqr["payload_y"], color="red", label="LQR")
        ax.plot(route_vel_mpc["payload_x"], route_vel_mpc["payload_y"], color="blue", label="MPC")
        ax.set_xlabel(r"$p_{L,1}$ [m]")
        ax.set_ylabel(r"$p_{L,2}$ [m]")
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title(f"Route Payload Path, LQR vs MPC, {speed} m/s")
        fig.savefig(FIG_DIR / f"route_payload_path_lqr_vel_mpc_{speed}mps.pdf", bbox_inches="tight")

        # payload distance to terrain over the route
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        ax.plot(route_lqr["t"], d_lqr, color="red", label="LQR")
        ax.plot(route_vel_mpc["t"], d_vel_mpc, color="blue", label="MPC")
        ax.axhline(params.h_ref, color="black", linestyle="--", label=r"$h_\mathrm{ref}$")
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$d_t$ [m]")
        ax.legend()
        ax.set_title(f"Distance to Terrain, LQR vs MPC, {speed} m/s")
        fig.savefig(FIG_DIR / f"route_distance_to_terrain_lqr_vel_mpc_{speed}mps.pdf", bbox_inches="tight")
    print(f"saved figures to {FIG_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim", choices=["velocity_step", "route", "route_vel", "wall", "paper"], help="which saved runs to plot")
    args = parser.parse_args()

    if args.sim == "velocity_step":
        plot_velocity_step()
    elif args.sim == "route":
        plot_route([("LQR", load_run("route_lqr"), "red"), ("MPC", load_run("route_mpc"), "blue")], "Unittest Route")
    elif args.sim == "route_vel":
        plot_route([("MPC", load_run("route_vel_mpc"), "blue")], "Unittest Route, Velocity Tracking MPC")
    elif args.sim == "wall":
        plot_wall()
    else:
        plot_paper()
    plt.show()


if __name__ == "__main__":
    main()
