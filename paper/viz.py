"""
viser scenes for the point cloud, the route and the playback of the runs.
Plays back the saved route runs, run route_sim.py first, or the wall runs with --sim wall, run wall_sim.py first.
    python3 paper/viz.py
    python3 paper/viz.py --mpc-only
    python3 paper/viz.py --sim wall
    python3 paper/viz.py --sim route_vel  (MPC only, route_vel_sim.py has no LQR run)
"""
import params
from log import load_run, STATE_COLUMNS, CLOSEST_COLUMNS, REF_COLUMNS
from route import Route, load_waypoints
from route_sim import CLOUD_FILE, ROUTE_FILE
from terrain import read_ply
from synthetic_terrain import WallTerrain

import argparse
import time

import matplotlib
import numpy as np
import viser


def show_terrain(server, points):
    """
    Point cloud gray shaded by height, dark low to light high, clipped to the 1st and 99th percentile so outliers
    don't flatten it
    """
    lo, hi = np.percentile(points[:, 2], [1, 99])
    shade = 0.2 + 0.7*np.clip((points[:, 2] - lo)/(hi - lo), 0, 1)
    terrain_colors = (255*matplotlib.colormaps["gray"](shade)[:, :3]).astype(np.uint8)
    server.scene.add_point_cloud("/terrain", points=points, colors=terrain_colors, point_size=0.05)


def show_route(server, waypoints, plan):
    """
    Numbered waypoint markers and the legs between them
    """
    server.scene.remove_by_name("/route")
    for i, w in enumerate(waypoints):
        server.scene.add_icosphere(f"/route/{i + 1}", radius=0.3, color=(0, 255, 255), position=w)
    server.scene.add_line_segments("/route/legs", points=np.stack([plan[:-1], plan[1:]], axis=1),
                                   colors=(0, 255, 255), thickness=0.05)


def show_runs(server, runs, margin, dt):
    """
    Paths, drone systems, the closest point each payload sees and its reference, moved by a time slider.
    runs maps a name to (t, X, C, Ref, color)
    """
    handles = {}
    for name, (t_run, X_run, C_run, Ref_run, color) in runs.items():
        server.scene.add_spline_catmull_rom(f"/{name}/drone_path", points=X_run[:, 0:3], color=color, thickness=0.04,
                                            segments=len(t_run))
        server.scene.add_spline_catmull_rom(f"/{name}/payload_path", points=X_run[:, 6:9], color=color, thickness=0.08,
                                            segments=len(t_run))
        handles[name] = (server.scene.add_icosphere(f"/{name}/drone", radius=0.4, color=color),
                         server.scene.add_icosphere(f"/{name}/payload", radius=0.25, color=color),
                         server.scene.add_icosphere(f"/{name}/closest", radius=0.15, color=(255, 0, 255)),
                         server.scene.add_icosphere(f"/{name}/reference", radius=0.25, color=(0, 255, 0)),
                         server.scene.add_line_segments(f"/{name}/tether", points=np.zeros((2, 2, 3)),
                                                        colors=np.array([[(0, 0, 0)]*2, [(255, 0, 255)]*2]),
                                                        thickness=0.03))

    server.scene.remove_by_name("/mpc/bubble")

    # terrain infractions, a sphere on the terrain where each payload comes within margin of it, shown from that time on
    infractions = {}
    for name, (t_run, X_run, C_run, Ref_run, color) in runs.items():
        server.scene.remove_by_name(f"/{name}/infractions")
        inf = np.linalg.norm(X_run[:, 6:9] - C_run, axis=1) < margin
        starts = np.flatnonzero(inf & ~np.concatenate([[False], inf[:-1]]))  # first step of each infraction
        infractions[name] = [(t_run[k], server.scene.add_icosphere(f"/{name}/infractions/{j}", radius=0.4, color=color,
                                                                   opacity=0.6, position=C_run[k], visible=False))
                             for j, k in enumerate(starts)]
    print("terrain infractions, " + ", ".join(f"{name.upper()} {len(infractions[name])}" for name in runs))

    t_end = max(run[0][-1] for run in runs.values())  # [s] end of the longest run, the shorter ones hold their last state
    server.gui.reset()
    slider = server.gui.add_slider("t [s]", min=0, max=t_end, step=dt, initial_value=0)
    play = server.gui.add_button("Play")

    @slider.on_update
    def show_time(_):
        """
        Move the drone systems, their closest points and references to the slider time,
        and show the terrain infractions up to it
        """
        for name, (t_run, X_run, C_run, Ref_run, color) in runs.items():
            i = np.argmin(np.abs(t_run - slider.value))
            drone, payload, closest, reference, tether = handles[name]
            drone.position = X_run[i, 0:3]
            payload.position = X_run[i, 6:9]
            closest.position = C_run[i]
            reference.position = Ref_run[i]
            tether.points = np.array([[X_run[i, 0:3], X_run[i, 6:9]], [X_run[i, 6:9], C_run[i]]])
            for t_inf, marker in infractions[name]:
                marker.visible = bool(slider.value >= t_inf)

    @play.on_click
    def play_log(_):
        """
        Step the slider through the runs in real time
        """
        for t in np.arange(0, t_end + dt, dt):
            slider.value = min(t, t_end)
            time.sleep(dt)

    show_time(None)


def show_closest_points(server, name, X_run, C_run):
    """
    Every closest point the run chose along its path, and a line from the payload at each step to the point it chose
    """
    server.scene.add_point_cloud(f"/{name}/closest_points", points=np.unique(C_run, axis=0), colors=(255, 0, 255),
                                 point_size=0.15)
    server.scene.add_line_segments(f"/{name}/closest_lines", points=np.stack([X_run[:, 6:9], C_run], axis=1),
                                   colors=(255, 0, 255), thickness=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpc-only", action="store_true", help="show only the MPC run")
    parser.add_argument("--sim", choices=["route", "route_vel", "wall"], default="route", help="which saved runs to play back")
    args = parser.parse_args()

    if args.sim in ("route", "route_vel"):
        points = read_ply(CLOUD_FILE)
        waypoints = load_waypoints(ROUTE_FILE)
        plan = Route(waypoints).plan
    else:
        # synthetic ground and wall, the straight flight path of the velocity step is the one leg
        points = WallTerrain().points()
        x_end = params.SPEED*(params.T_STOP - params.T_START)
        waypoints = np.array([[0, 0, params.h_ref], [x_end, 0, params.h_ref]])
        plan = waypoints

    # runs saved by route_sim.py, route_vel_sim.py or wall_sim.py, route_vel_sim.py only has the MPC
    runs = {}
    mpc_only = args.mpc_only or args.sim == "route_vel"
    controllers = [("mpc", (0, 0, 255))] if mpc_only else [("lqr", (255, 0, 0)), ("mpc", (0, 0, 255))]
    for name, color in controllers:
        df = load_run(f"{args.sim}_{name}")
        runs[name] = (df["t"].to_numpy(), df[STATE_COLUMNS].to_numpy(), df[CLOSEST_COLUMNS].to_numpy(),
                      df[REF_COLUMNS].to_numpy(), color)

    # point cloud, route and the runs, moved by the time slider
    server = viser.ViserServer()
    show_terrain(server, points)
    show_route(server, waypoints, plan)
    show_runs(server, runs, params.margin, params.dt_mpc)
    # closest points the MPC chose along its path
    t_mpc, X_mpc, C_mpc, Ref_mpc, color = runs["mpc"]
    show_closest_points(server, "mpc", X_mpc, C_mpc)

    print("viser running, Ctrl+C to quit")
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
