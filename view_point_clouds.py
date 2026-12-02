"""
View the point clouds in the browser with viser
"""
import time
from pathlib import Path

import numpy as np
import viser

MAX_POINTS = 2_000_000


def read_ply(path):
    """
    Read a binary little endian PLY with float vertex properties
    """
    with open(path, "rb") as f:
        names = []
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property float"):
                names.append(line.split()[-1])
        offset = f.tell()

    data = np.fromfile(path, dtype=[(name, "<f4") for name in names], count=n, offset=offset)
    points = np.stack([data["x"], data["y"], data["z"]], axis=1)

    return points


def height_colors(z):
    """
    Blue (low) to red (high) colors from height
    """
    lo, hi = np.percentile(z, [1, 99])
    t = np.clip((z - lo) / (hi - lo), 0, 1)[:, None]
    colors = ((1 - t) * np.array([0, 0, 255]) + t * np.array([255, 0, 0])).astype(np.uint8)

    return colors


def main():
    repo_root = Path(__file__).resolve().parent
    paths = {
        "excavation": repo_root / "data/excavation/excavation.ply",
        "parking_lot": repo_root / "data/parking_lot/points.ply",
    }

    server = viser.ViserServer()
    handles = {}
    for name, path in paths.items():
        points = read_ply(path)
        print(f"{name}: {len(points)} points")
        points = points[::int(np.ceil(len(points) / MAX_POINTS))]
        points = points - points.mean(axis=0)
        handles[name] = server.scene.add_point_cloud(
            f"/{name}",
            points=points,
            colors=height_colors(points[:, 2]),
            point_size=0.05,
        )

    dropdown = server.gui.add_dropdown("Point cloud", options=tuple(paths))

    @dropdown.on_update
    def _(_):
        for name, handle in handles.items():
            handle.visible = name == dropdown.value

    handles["parking_lot"].visible = False

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
