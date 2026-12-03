import params
from model import linear_mpc_model
from terrain import FIELD_AXIS

import casadi as ca
import numpy as np


class TerrainMPC:
    """
    CFTOC on the linearized acceleration input model with the LiDAR terrain constraint
    method "plane": closest point plane, terrain parameters [n, d - n^T p_L(t)]
    method "field": distance field, terrain parameters [p_L(t), D flattened in Fortran order]
    """

    def __init__(self, x_B, use_h_ref=False, method="plane"):
        N = params.N
        Ad, Bd = linear_mpc_model(params.DT_MPC, params.TAU_LAG)
        x_B = np.concatenate([x_B, np.zeros(2)])

        opti = ca.Opti()
        X = opti.variable(14, N + 1)
        U = opti.variable(3, N)
        eps = opti.variable(N)
        s = opti.variable(N)  # speed slack, the hard v_max goes infeasible under model mismatch
        x0 = opti.parameter(14)

        if method == "plane":
            T = opti.parameter(4)

            def h(k):
                h_k = ca.dot(T[0:3], X[6:9, k]) + T[3]

                return h_k
        else:
            T = opti.parameter(3 + len(FIELD_AXIS)**3)
            field = ca.interpolant("field", "linear", [FIELD_AXIS]*3)

            def h(k):
                h_k = field(X[6:9, k] - T[0:3], T[3:]) - params.R_SAFE

                return h_k

        cost = params.RHO*ca.sum1(eps) + params.RHO*ca.sum1(s)
        for k in range(N):
            dx = X[:, k] - x_B
            cost += ca.bilin(params.Q, dx, dx) + ca.bilin(params.R, U[:, k], U[:, k])
            if use_h_ref:
                cost += params.Q_H*(h(k) - params.H_REF)**2
        dx = X[:, N] - x_B
        cost += ca.bilin(params.P, dx, dx)
        if use_h_ref:
            cost += params.Q_H*(h(N) - params.H_REF)**2
        opti.minimize(cost)

        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            opti.subject_to(X[:, k + 1] == Ad @ X[:, k] + Bd @ U[:, k])
            opti.subject_to(opti.bounded(-params.U_MAX, U[:, k], params.U_MAX))
        # speed and terrain from k = 1, the measured state may already violate them
        for k in range(1, N + 1):
            opti.subject_to(ca.sumsqr(X[9:12, k]) <= (params.V_MAX + s[k - 1])**2)
            opti.subject_to(h(k) >= -eps[k - 1])
        opti.subject_to(eps >= 0)
        opti.subject_to(s >= 0)

        # terminal set, payload at rest under the drone. v_D3 - v_L3 is constant in the
        # linear model, so v_D3 = 0 is left out or the measured tether stretch rate makes it infeasible
        opti.subject_to(X[3:5, N] == 0)
        opti.subject_to(X[9:12, N] == 0)
        opti.subject_to(X[6:8, N] == X[0:2, N])
        opti.subject_to(X[12:14, N] == 0)

        opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 200})
        self.f = opti.to_function("mpc", [x0, T, X, U], [X, U])
        self.X_guess = None
        self.U_guess = np.zeros((3, N))

    def solve(self, x, T):
        """
        First optimal drone acceleration from the measured state and terrain parameters
        x = [p_D, v_D, p_L, v_L, a_D1, a_D2]
        """
        if self.X_guess is None:
            self.X_guess = np.tile(x, (params.N + 1, 1)).T
        X, U = self.f(x, T, self.X_guess, self.U_guess)
        self.X_guess, self.U_guess = X, U
        u = np.array(U[:, 0]).flatten()

        return u
