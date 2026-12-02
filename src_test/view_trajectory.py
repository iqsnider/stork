"""
Show the simulated trajectories over the excavation point cloud with viser
"""
import time

import params
from sim import REPO_ROOT, run
from terrain import read_ply

import matplotlib
import numpy as np
import viser


def rgb(name):
    """
    0-255 RGB from a matplotlib color name
    """
    color = tuple(int(255*v) for v in matplotlib.colors.to_rgb(name))

    return color


def main():
    points = read_ply(REPO_ROOT / "data/excavation/excavation.ply")[::10]
    cases = {"tracking cost": False, "tracking + AGL cost": True}
    colors = {"tracking cost": "tab:blue", "tracking + AGL cost": "tab:orange"}
    logs = {name: run(points, use_h_ref) for name, use_h_ref in cases.items()}

    server = viser.ViserServer()

    # gray terrain shaded by height
    lo, hi = np.percentile(points[:, 2], [1, 99])
    shade = 0.3 + 0.6*np.clip((points[:, 2] - lo)/(hi - lo), 0, 1)
    terrain_colors = (255*matplotlib.colormaps["gray"](shade)[:, :3]).astype(np.uint8)
    server.scene.add_point_cloud("/terrain", points=points, colors=terrain_colors,
                                 point_size=0.05, precision="float32")

    handles = {}
    for name, log in logs.items():
        X = log["x"]
        color = rgb(colors[name])
        server.scene.add_spline_catmull_rom(f"/{name}/payload_path", points=X[:, 6:9], color=color, thickness=0.08)
        server.scene.add_spline_catmull_rom(f"/{name}/drone_path", points=X[:, 0:3], color=color, thickness=0.04)
        handles[name] = {
            "drone": server.scene.add_icosphere(f"/{name}/drone", radius=0.4, color=color),
            "payload": server.scene.add_icosphere(f"/{name}/payload", radius=params.R_CYL/2, color=color),
            "closest": server.scene.add_icosphere(f"/{name}/closest_point", radius=0.15, color=rgb("red")),
        }

    t_end = max(log["t"][-1] for log in logs.values())
    slider = server.gui.add_slider("t [s]", min=0, max=t_end, step=params.DT_MPC, initial_value=0)
    play = server.gui.add_checkbox("Play", initial_value=False)

    def update(t):
        """
        Move the drone, payload, cable and closest LiDAR point of each case to time t
        """
        for name, log in logs.items():
            i = min(round(t/params.DT_MPC), len(log["t"]) - 1)
            p_D, p_L, c = log["x"][i, 0:3], log["x"][i, 6:9], log["c"][i]
            handles[name]["drone"].position = p_D
            handles[name]["payload"].position = p_L
            handles[name]["closest"].position = c
            server.scene.add_line_segments(f"/{name}/cable", points=np.array([[p_D, p_L], [p_L, c]]),
                                           colors=np.array([[rgb("black")] * 2, [rgb("red")] * 2]),
                                           thickness=0.03)

    slider.on_update(lambda _: update(slider.value))
    update(0)

    while True:
        if play.value:
            slider.value = (slider.value + params.DT_MPC) % t_end
        time.sleep(params.DT_MPC)


if __name__ == "__main__":
    main()
