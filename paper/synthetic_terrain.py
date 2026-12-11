"""
Terrain set up by hand, flat ground with a tall vertical wall at an angle to the flight path, in place of the
excavation point cloud. Each surface is a rectangle sampled on a square grid, and the closest point query returns the
same point a KD-tree query on the sampled cloud would, without building the cloud
"""
import params

import numpy as np
from scipy.spatial import cKDTree


class Rectangle:
    """
    Rectangle from the corner origin along the edges u_edge and v_edge, sampled every spacing along both edges
    """

    def __init__(self, origin, u_edge, v_edge, spacing):
        self.origin = np.asarray(origin, dtype=float)
        self.u_hat = u_edge/np.linalg.norm(u_edge)
        self.v_hat = v_edge/np.linalg.norm(v_edge)
        self.spacing = spacing
        self.n_u = int(np.linalg.norm(u_edge)//spacing)  # grid steps along each edge
        self.n_v = int(np.linalg.norm(v_edge)//spacing)

    def points(self):
        """
        All grid points of the rectangle
        """
        i, j = np.meshgrid(np.arange(self.n_u + 1), np.arange(self.n_v + 1), indexing="ij")
        P = (self.origin + (i.reshape(-1, 1)*self.u_hat + j.reshape(-1, 1)*self.v_hat)*self.spacing)

        return P

    def closest_point(self, p):
        """
        Grid point closest to p, the squared distance splits into the in plane coordinates and the offset from the
        plane, so rounding each in plane coordinate to the grid and clipping it to the edges gives the closest one
        """
        d = p - self.origin
        i = np.clip(np.round(d@self.u_hat/self.spacing), 0, self.n_u)
        j = np.clip(np.round(d@self.v_hat/self.spacing), 0, self.n_v)
        c = self.origin + (i*self.u_hat + j*self.v_hat)*self.spacing

        return c


class WallTerrain:
    """
    Flat ground at z = 0 with a vertical wall that crosses the flight path y = 0 at WALL_X_CROSS, WALL_ANGLE from it.
    The wall comes in from y < 0 ahead of the drone, so it closes in on the path from the side until they cross
    """

    def __init__(self, spacing=params.CLOUD_SPACING):
        x0, x1 = params.GROUND_X
        y0, y1 = params.GROUND_Y
        ground = Rectangle([x0, y0, 0], np.array([x1 - x0, 0, 0]), np.array([0, y1 - y0, 0]), spacing)

        d_wall = np.array([np.cos(params.WALL_ANGLE), np.sin(params.WALL_ANGLE), 0])  # along the wall
        wall_start = np.array([params.WALL_X_CROSS, 0, 0]) - params.WALL_LEN_BEFORE*d_wall
        wall = Rectangle(wall_start, (params.WALL_LEN_BEFORE + params.WALL_LEN_AFTER)*d_wall,
                         np.array([0, 0, params.WALL_HEIGHT]), spacing)

        self.surfaces = [ground, wall]

        # sampled cloud and its KD-tree for the lidar radius queries, the closest point does not need them
        self.cloud = self.points()
        self.tree = cKDTree(self.cloud)

    def points(self):
        """
        Sampled point cloud of the terrain, for plots and the viser scene
        """
        P = np.vstack([s.points() for s in self.surfaces])

        return P

    def closest_point(self, p_L):
        """
        Closest point in the sampled cloud to the payload position, same as terrain.closest_point on the full cloud
        """
        C = np.array([s.closest_point(p_L) for s in self.surfaces])
        c_t = C[np.argmin(np.linalg.norm(C - p_L, axis=1))]

        return c_t

    def sensed_points(self, p_L, radius):
        """
        Points in the sampled cloud within radius of the payload position, same as terrain.sensed_points
        """
        S = self.cloud[self.tree.query_ball_point(p_L, radius)]

        return S
