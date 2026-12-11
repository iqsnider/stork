"""
Linear model used by the controllers, its zero-order hold discretization and the LQR gains
"""
import params

import numpy as np
import scipy.linalg

g = params.GRAVITY
L = params.TETHER_LEN

# 10 state model, vertical drone position and velocity are dropped since the tether ties them to the payload
# [p_D1, p_D2, v_D1, v_D2, p_L1, p_L2, p_L3, v_L1, v_L2, v_L3]
A = np.array([[0,0,1,0,0,0,0,0,0,0],
              [0,0,0,1,0,0,0,0,0,0],
              [0,0,0,0,0,0,0,0,0,0],
              [0,0,0,0,0,0,0,0,0,0],
              [0,0,0,0,0,0,0,1,0,0],
              [0,0,0,0,0,0,0,0,1,0],
              [0,0,0,0,0,0,0,0,0,1],
              [g/L,0,0,0,-g/L,0,0,0,0,0],
              [0,g/L,0,0,0,-g/L,0,0,0,0],
              [0,0,0,0,0,0,0,0,0,0]])

B = np.array([[0,0,0],
              [0,0,0],
              [1,0,0],
              [0,1,0],
              [0,0,0],
              [0,0,0],
              [0,0,0],
              [0,0,0],
              [0,0,0],
              [0,0,1]])

nx = A.shape[0]
nu = B.shape[1]

# discrete model with the input held over each step (zero-order hold),
# the exponential of [[A, B], [0, 0]]*dt_mpc contains A_d and B_d
M = scipy.linalg.expm(np.block([[A, B], [np.zeros((nu, nx + nu))]])*params.dt_mpc)
A_d = M[:nx, :nx]
B_d = M[:nx, nx:]

# terminal cost from the discrete LQR, stands in for the cost past the horizon
P = scipy.linalg.solve_discrete_are(A_d, B_d, params.Q, params.R)

# baseline LQR controller
# riccati gain
P_baseline = scipy.linalg.solve_continuous_are(A, B, params.Q, params.R)
K_baseline = np.linalg.inv(params.R)@B.T@P_baseline
