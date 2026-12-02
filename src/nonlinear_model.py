from . import config

import math
import numpy as np

# Returns derivative of state
def nonlinear_ode(x, u) -> np.ndarray:
    """
    16 state nonlinear drone with taut tether-suspended payload system
    """
    return np.array(_derivatives(x, u, math.sin, math.cos))


def symbolic_ode(x, u):
    """CasADi expression using the same equations as the numerical plant."""
    import casadi as ca

    return ca.vertcat(*_derivatives(x, u, ca.sin, ca.cos))


def _derivatives(x, u, sin, cos):
    mD = config.MASS_DRONE
    mP = config.MASS_PAYLOAD
    g = config.GRAVITY
    L = config.TETHER_LEN
    J = config.J

    Jxx, Jyy, Jzz = J[0, 0], J[1, 1], J[2, 2]

    phi, theta, psi = x[6], x[7], x[8]
    p, q, r = x[9], x[10], x[11]
    alx, aly = x[12], x[13]
    alx_d, aly_d = x[14], x[15]

    C_Sigma, n1, n2, n3 = (u[i] for i in range(4))

    sp, cp = sin(phi), cos(phi)
    st, ct = sin(theta), cos(theta)
    sy, cy = sin(psi), cos(psi)

    sax, cax = sin(alx), cos(alx)
    say, cay = sin(aly), cos(aly)

    Ftx = C_Sigma * (cy*st*cp + sy*sp)
    Fty = C_Sigma * (sy*st*cp - cy*sp)
    Ftz = C_Sigma * ct*cp

    # unit vector for the direction of the payload relative to the inertial vertical
    qI = [sax*cay, say, -cax*cay]

    T = -(mP * (Ftz*cax*cay - Fty*say - Ftx*cay*sax
                + L*aly_d**2*mD + L*alx_d**2*mD*cay**2)) / (mD + mP)
    # tension along the cable, drone toward load
    F_cable_I = [T*component for component in qI]

    # translational acceleration inertial frame
    ddx = Ftx/mD - F_cable_I[0]/mD
    ddy = Fty/mD - F_cable_I[1]/mD
    ddz = Ftz/mD - g - F_cable_I[2]/mD

    # euler rates
    tt = st / ct
    phi_dot = p + (sp*q + cp*r)*tt
    theta_dot = cp*q - sp*r
    psi_dot = (sp*q + cp*r)/ct

    # body angular velocities
    p_dot = (n1 - (Jyy - Jzz)*q*r) / Jxx
    q_dot = (n2 - (Jzz - Jxx)*p*r) / Jyy
    r_dot = (n3 - (Jxx - Jyy)*p*q) / Jzz

    alpha_x_ddot = (-(cax*Ftx + sax*Ftz) / (mD*L*cay)
                    + 2*(say/cay)*alx_d*aly_d)

    alpha_y_ddot = (-(cay*Fty + say*(cax*Ftz - sax*Ftx)) / (mD*L)
                    - say*cay*alx_d**2)
    # output xdot
    return [x[3], x[4], x[5],
            ddx, ddy, ddz,
            phi_dot, theta_dot, psi_dot,
            p_dot, q_dot, r_dot,
            alx_d, aly_d,
            alpha_x_ddot, alpha_y_ddot]


def payload_state(X) -> tuple[np.ndarray, np.ndarray]:
    """
    Payload position and velocity in the world frame from a state history.
    """
    L = config.TETHER_LEN

    sax, cax = np.sin(X[:, 12]), np.cos(X[:, 12])
    say, cay = np.sin(X[:, 13]), np.cos(X[:, 13])
    alx_d, aly_d = X[:, 14], X[:, 15]

    r_rel = L*np.column_stack([sax*cay, say, -cax*cay])
    dr_rel = L*np.column_stack([cax*cay*alx_d - sax*say*aly_d,
                                cay*aly_d,
                                sax*cay*alx_d + cax*say*aly_d])

    return X[:, 0:3] + r_rel, X[:, 3:6] + dr_rel
