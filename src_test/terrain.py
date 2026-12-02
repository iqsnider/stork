import params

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


def ground_height(points, xy, radius=1):
    """
    Terrain height under xy, low percentile of the nearby points
    """
    near = np.linalg.norm(points[:, :2] - xy, axis=1) < radius
    z = np.percentile(points[near, 2], 5)

    return z


def sense(points, p_L):
    """
    LiDAR points inside the sensing sphere around the payload
    """
    inside = np.linalg.norm(points - p_L, axis=1) < params.SENSE_RADIUS
    C = points[inside]

    return C


def closest_point(C, p_L):
    """
    LiDAR point closest to the safety cylinder, its distance d and normal n
    """
    z_lo, z_hi = p_L[2] - params.H_B, p_L[2] + params.H_C

    # distance outside the cylinder radially and vertically
    rel = C[:, :2] - p_L[:2]
    rho = np.linalg.norm(rel, axis=1)
    dr = np.maximum(rho - params.R_CYL, 0)
    dz = np.maximum(np.maximum(z_lo - C[:, 2], C[:, 2] - z_hi), 0)
    i = np.argmin(np.hypot(dr, dz))
    c = C[i]

    # closest cylinder point, clip c into the cylinder
    q = c.copy()
    if rho[i] > params.R_CYL:
        q[:2] = p_L[:2] + rel[i]*params.R_CYL/rho[i]
    q[2] = np.clip(c[2], z_lo, z_hi)

    d = np.linalg.norm(q - c)
    n = (q - c)/d if d > 0 else np.array([0, 0, 1])  # point inside the cylinder, push up

    return c, d, n
