"""
Point cloud loading and lidar queries, the lidar is on the payload
"""
import numpy as np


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
    points = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(float)

    return points


def sensed_points(tree, points, p_L, radius):
    """
    Returns the points in the terrain that are within radius of the payload position, tree is the KD-tree of points
    """
    C = points[tree.query_ball_point(p_L, radius)]

    return C


def closest_lidar_point_to_payload(p_L, points):
    """
    Returns the closest point in the terrain to the payload position and its distance
    """
    dists = np.linalg.norm(points - p_L, axis=1)
    closest_idx = np.argmin(dists)
    closest_point = points[closest_idx]
    d = dists[closest_idx]

    return closest_point, d


def closest_point(tree, points, p_L):
    """
    Closest point in the full cloud to the payload, found with the KD-tree and no sensing radius so one always exists
    """
    d_t, i_t = tree.query(p_L)
    c_t = points[i_t]

    return c_t
