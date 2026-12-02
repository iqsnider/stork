import config
import transformations as tf
import params

import math
import numpy as np
from scipy.linalg import expm


def tether_ode(x, u):
    """
    18 state drone with spring-damper tether and payload
    x = [p_D, v_D, p_L, v_L, phi, theta, psi, p, q, r], u = [C_Sigma, n1, n2, n3]
    """
    mD = config.MASS_DRONE
    mL = config.MASS_PAYLOAD
    g = config.GRAVITY
    L = config.TETHER_LEN
    J = config.J

    p_D, v_D = x[0:3], x[3:6]
    p_L, v_L = x[6:9], x[9:12]
    phi, theta, psi = x[12], x[13], x[14]
    Omega = x[15:18]
    p, q, r = Omega

    C_Sigma = u[0]
    tau = np.array(u[1:4])

    sp, cp = math.sin(phi), math.cos(phi)
    st, ct = math.sin(theta), math.cos(theta)

    g_E = np.array([0, 0, -g])
    b3 = tf.T_IB(phi, theta, psi)[:, 2]

    # cable from payload to drone, tension F along it
    r_cable = p_D - p_L
    r_len = np.linalg.norm(r_cable)
    r_hat = r_cable / r_len
    F = params.K_T*(r_len - L) + params.C_T*(r_hat @ (v_D - v_L))

    a_D = C_Sigma/mD * b3 + g_E - F/mD * r_hat
    a_L = g_E + F/mL * r_hat

    # euler rates
    tt = st / ct
    phi_dot = p + (sp*q + cp*r)*tt
    theta_dot = cp*q - sp*r
    psi_dot = (sp*q + cp*r)/ct

    Omega_dot = np.linalg.solve(J, tau - np.cross(Omega, J @ Omega))

    x_dot = np.concatenate([v_D, a_D,
                            v_L, a_L,
                            [phi_dot, theta_dot, psi_dot],
                            Omega_dot])

    return x_dot


def linear_mpc_model(dt, tau):
    """
    Discrete linearized hover model with drone acceleration input, zero order hold
    x = [p_D, v_D, p_L, v_L, a_D1, a_D2], u = drone acceleration
    the horizontal drone acceleration a_D lags u with time constant tau (inner loop attitude)
    """
    g = config.GRAVITY
    L = config.TETHER_LEN

    A = np.zeros((14, 14))
    A[0:3, 3:6] = np.eye(3)
    A[3:5, 12:14] = np.eye(2)
    A[6:9, 9:12] = np.eye(3)
    A[9, 6], A[9, 0] = -g/L, g/L
    A[10, 7], A[10, 1] = -g/L, g/L
    A[12:14, 12:14] = -np.eye(2)/tau

    B = np.zeros((14, 3))
    B[5, 2] = 1
    B[11, 2] = 1
    B[12:14, 0:2] = np.eye(2)/tau

    # exact discretization from the exponential of the augmented [A B; 0 0] matrix
    M = np.zeros((17, 17))
    M[:14, :14] = A
    M[:14, 14:] = B
    E = expm(M*dt)
    Ad, Bd = E[:14, :14], E[:14, 14:]

    return Ad, Bd
