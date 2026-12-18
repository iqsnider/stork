"""
Payload reference along a closed route of waypoints, for the controllers and the MPC horizon
"""
import params
from model import nx

import json

import numpy as np


def load_waypoints(path):
    """
    Payload waypoints of a route file
    """
    with open(path) as f:
        waypoints = np.array(json.load(f)["waypoints"])

    return waypoints


class Route:
    """
    Closed route through the waypoints back to the first one
    plan: waypoints with the first one repeated at the end
    leg_len: [m] horizontal length of each leg
    s_wp: [m] distance along the plan at each waypoint
    """

    def __init__(self, waypoints):
        self.plan = np.vstack([waypoints, waypoints[0:1]])
        self.leg_len = np.linalg.norm(np.diff(self.plan[:, 0:2], axis=0), axis=1)
        self.s_wp = np.concatenate([[0], np.cumsum(self.leg_len)])

    def leg(self, s):
        """
        Index of the leg that the distance s along the route is on
        """
        i = min(np.searchsorted(self.s_wp, s, side="right") - 1, len(self.leg_len) - 1)

        return i

    def reference(self, s, t_hold, t, t_start, speed, p_L, dt):
        """
        Payload reference at distance s along the route, and s and t_hold for the next step of length dt.
        The reference moves along each leg at speed from t_start and stops at the waypoint at the end of the leg, it
        holds there until the payload p_L gets within ARRIVE_RADIUS of it horizontally and then for T_CORNER more,
        t_hold is the time held since the payload got there. The height comes from the waypoints, the controllers
        replace it with the height reference
        """
        plan, leg_len, s_wp = self.plan, self.leg_len, self.s_wp
        i = self.leg(s)
        p_ref = plan[i] + (plan[i+1] - plan[i])*(s - s_wp[i])/leg_len[i]
        v_ref = np.zeros(3)
        at_corner = s in s_wp[1:]
        if at_corner and (t_hold > 0 or np.linalg.norm(p_L[0:2] - p_ref[0:2]) < params.ARRIVE_RADIUS):
            t_hold += dt  # the payload got to the corner, settling
        if t >= t_start and s < s_wp[-1] and (not at_corner or t_hold >= params.T_CORNER):
            v_ref[0:2] = speed*(plan[i+1, 0:2] - plan[i, 0:2])/leg_len[i]
            s = min(s + speed*dt, s_wp[i+1])  # stops exactly on the next corner
            t_hold = 0

        return p_ref, v_ref, s, t_hold

    def horizon(self, s, p_ref, v_ref, speed):
        """
        MPC horizon reference (nx by N+1) from the reference p_ref, v_ref at distance s along the route. A moving
        reference follows its leg at speed and stops at the corner at the end of it, where the reference waits for the
        payload, so the MPC sees the stop coming. A waiting or finished reference holds still over the horizon
        """
        plan, leg_len, s_wp = self.plan, self.leg_len, self.s_wp
        N = params.N
        i = self.leg(s)
        X_ref = np.zeros((nx, N+1))
        for j in range(N+1):
            p, v = p_ref, v_ref
            if np.any(v_ref):
                s_j = min(s + speed*j*params.dt_mpc, s_wp[i+1])
                p = plan[i] + (plan[i+1] - plan[i])*(s_j - s_wp[i])/leg_len[i]
                v = v_ref if s_j < s_wp[i+1] else np.zeros(3)
            X_ref[:, j] = [p[0], p[1], v[0], v[1], p[0], p[1], p[2], v[0], v[1], v[2]]

        return X_ref
