"""
Parameters for the terrain following MPC test
"""
import numpy as np

# tether spring-damper
K_T = 10000  # [N/m]
C_T = 200  # [N s/m]

# simulation
DT_SIM = 0.001  # [s]
T_MAX = 90  # [s]

# MPC, state order [p_D, v_D, p_L, v_L, a_D1, a_D2]
DT_MPC = 0.2  # [s]
N = 40
TAU_LAG = 0.3  # [s] inner loop attitude time constant, near 0 recovers the draft model
U_MAX = 2  # [m/s^2]
V_MAX = 1.5  # [m/s]
Q = np.diag([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
R = np.eye(3)
P = 10*Q
RHO = 1000  # slack penalty
Q_H = 20  # terrain height tracking weight
H_REF = 0.5  # [m] cylinder bottom to terrain, payload AGL = H_REF + H_B

# LiDAR and safety cylinder (plane method)
SENSE_RADIUS = 10  # [m]
R_CYL = 1  # [m]
H_B = 0.5  # [m]
H_C = 0.5  # [m]

# distance field method, safety sphere around the payload
VOXEL = 0.5  # [m]
R_SAFE = 0.5  # [m]

# task, payload start and goal xy in the excavation cloud, held AGL meters above ground
A = [-17, -45]  # east of the backhoe at x -25 to -22
B = [18, -45]
AGL = 1  # [m]
