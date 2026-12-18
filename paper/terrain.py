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


def voxel_downsample(points, voxel):
    """
    One point per occupied voxel of a world fixed grid with edge voxel, the mean of the points in it
    """
    _, inverse, counts = np.unique(np.floor(points/voxel).astype(int), axis=0, return_inverse=True,
                                   return_counts=True)
    inverse = inverse.reshape(-1)
    S = np.zeros((len(counts), 3))
    np.add.at(S, inverse, points)
    S = S/counts[:, None]

    return S


def prune_shadowed_points(S, p_L, tol):
    """
    Keeps the points whose sphere constraint is not already implied by the tangent plane of a closer kept point.
    Going out from the point closest to the payload p_L, each kept point s_i makes the plane n_i'(p - s_i) >= r with n_i
    the unit normal from s_i to the payload, and drops every point s_j with n_i'(s_j - s_i) <= tol, since in front of
    that plane |p - s_j| >= n_i'(p - s_i) - n_i'(s_j - s_i) >= r - tol. Returned closest first
    """
    S = S[np.argsort(np.linalg.norm(S - p_L, axis=1))]
    alive = np.ones(len(S), dtype=bool)
    keep = []
    for i in range(len(S)):
        if not alive[i]:
            continue
        keep.append(i)
        n_i = (p_L - S[i])/np.linalg.norm(p_L - S[i])
        alive &= (S - S[i])@n_i > tol

    return S[keep]


def nearest_points(S, p_L, n):
    """
    The n points of S closest to the payload position, all of them when S has n or fewer
    """
    if len(S) > n:
        S = S[np.argpartition(np.linalg.norm(S - p_L, axis=1), n)[:n]]

    return S


class TrackedPoints:
    """
    Points of the sphere constraint kept across MPC steps, each with a weight in [0, 1] on its slack penalty. A point
    keeps its voxel index as its key. While it is selected its weight rises to 1 over T_FADE, once it is not it falls
    to 0 over T_FADE and is then dropped, so the planes fade in and out instead of jumping
    """

    def __init__(self, voxel, t_fade, dt):
        self.voxel = voxel
        self.dw = dt/t_fade  # weight change per step
        self.points = {}  # voxel index -> [point, weight]

    def update(self, S):
        """
        Selected points S of this step, returns the tracked points and their weights
        """
        selected = {tuple(np.floor(s/self.voxel).astype(int)): s for s in S}
        for key, s in selected.items():
            if key not in self.points:
                self.points[key] = [s, 0]
            self.points[key][0] = s
        for key in list(self.points):
            if key in selected:
                self.points[key][1] = min(1, self.points[key][1] + self.dw)
            else:
                self.points[key][1] -= self.dw
                if self.points[key][1] <= 1e-6:  # tolerance: repeated subtraction of dw leaves ~1e-17, not 0
                    del self.points[key]
        S_tracked = np.array([s for s, w in self.points.values()]).reshape(-1, 3)
        W = np.array([w for s, w in self.points.values()])

        return S_tracked, W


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
