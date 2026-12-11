"""
Parameters for the paper simulations, copied from notebooks/paper.ipynb
"""
import numpy as np

MASS_DRONE = 16.5  # [kg]
MASS_PAYLOAD = 5.65  # [kg]
MASS_TOTAL = MASS_DRONE + MASS_PAYLOAD  # [kg]
GRAVITY = 9.81  # [m/s^2]
TETHER_LEN = 9.6  # [m]
J = np.diag([0.08,
             0.08,
             0.129])
# spring constant
k_T = 1000000  # [N/m]
# damper constant
c_T = 200  # [Ns/m]

# fastest the drone can tilt
TILT_RATE_MAX = np.radians(30)  # [rad/s] taken from pilot override data 0902_142115
# largest tilt the drone is allowed
TILT_MAX = np.radians(50)  # [rad] ArduPilot ANGLE_MAX default, placeholder

# cost weights
# Q weighs the 10 state model error (model.A), x0 = x[[0, 1, 3, 4, 6, 7, 8, 9, 10, 11]] of the 18 state plant x
#   index   state                          from x       weight
#   0, 1    p_D1, p_D2   drone x, y        x[0], x[1]   0.5*q_weight
#   2, 3    v_D1, v_D2   drone vx, vy      x[3], x[4]   0.5*q_weight
#   4:7     p_L1..p_L3   payload x, y, z   x[6:9]       1*q_weight
#   7:10    v_L1..v_L3   payload vx,vy,vz  x[9:12]      1*q_weight
# the drone z and vz (x[2], x[5]) are dropped since the tether ties them to the payload
q_weight = 5
Q = q_weight*np.diag([0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1])
# velocity tracking weights of the wall MPC, Q without the horizontal positions, the payload height stays for the
# height reference
Q_VEL = q_weight*np.diag([0, 0, 0.5, 0.5, 0, 0, 1, 1, 1, 1])
rho = 1
R = rho*np.diag([1, 1, 1])
R_DELTA = 10*np.diag([1, 1, 1])  # MPC weight on the change of the input between steps, smooth commands don't excite the swing

# input limits
u_max_h = 3  # [m/s^2] horizontal acceleration magnitude
u_max_z = 3  # [m/s^2] vertical acceleration
ACCEL_RATE_MAX = GRAVITY*TILT_RATE_MAX  # [m/s^3] horizontal acceleration slew limit, a_h is about g*tilt near hover
ACCEL_RATE_MAX_Z = ACCEL_RATE_MAX  # [m/s^3] vertical acceleration slew limit in the MPC, placeholder
SWING_MAX = TETHER_LEN*np.sin(np.radians(15))  # [m] horizontal drone to payload offset, placeholder

# rates
MPC_FREQUENCY = 10  # [Hz]
BASELINE_FREQUENCY = 50  # [Hz]
PLANT_FREQUENCY = 400  # [Hz]
dt_mpc = 1/MPC_FREQUENCY
dt_plant = 1/PLANT_FREQUENCY

# MPC horizon
N = 40

# velocity step
T_START = 3  # [s] velocity step on
SPEED = 2  # [m/s] payload speed along x
T_STOP = T_START + 20  # [s] velocity step off
T_SETTLE = 10  # [s] simulated time after the stop

# point cloud controllers, both regulate the payload h_ref above the terrain beneath it
h_ref = 2  # [m] payload height reference above the terrain
margin = 0.1  # [m] sphere constraint margin inside the distance to the closest point
slack_weight = 1e4  # sphere constraint slack penalty, on the squared slack
SPHERE_RADIUS = 0.5  # [m] radius of the sphere around the payload that the sensed points have to stay out of
SENSING_RADIUS = 5  # [m] lidar range around the payload, the points in it make the sphere constraint
VOXEL_SIZE = 0.2  # [m] voxel grid that the sensed points are downsampled to, one point per voxel
N_SPHERE_POINTS = 20  # most points passed to the MPC after the pruning, the closest ones, one tangent plane each
T_FADE = 0.5  # [s] time for a sphere constraint plane to fade in once its point is selected, and out once it is not
PRUNE_TOL = 0.05  # [m] a point this far in front of a closer point's plane still counts as behind it, absorbs lidar noise

# route
N_WAYPOINTS = 4  # number of route waypoints to fly, from the first, closed back to the first one
ARRIVE_RADIUS = 0.5  # [m] horizontal distance to a corner that counts as the payload getting there
T_CORNER = 5  # [s] reference hold at a corner after the payload gets there
T_WAIT = 5  # [s] allowance per corner in the simulated time for the payload to get there

# wall scenario, flat ground with a tall vertical wall at an angle to the straight flight path along x (synthetic_terrain.py)
WALL_ANGLE = np.radians(30)  # [rad] angle between the wall and the flight path
WALL_X_CROSS = 30  # [m] x where the wall crosses the flight path y = 0
WALL_HEIGHT = 20  # [m] above the ground, taller than the drone so it can't be flown over
WALL_LEN_BEFORE = 40  # [m] wall length on the approach side of the crossing, along the wall
WALL_LEN_AFTER = 30  # [m] wall length past the crossing, along the wall
GROUND_X = (-10, 50)  # [m] x extent of the flat ground at z = 0
GROUND_Y = (-25, 25)  # [m] y extent of the flat ground at z = 0
CLOUD_SPACING = 0.1  # [m] grid spacing of the sampled points, close to the excavation cloud density
WALL_TARGET = np.array([40, 0])  # [m] payload target xy behind the wall, the reference velocity points at it
K_TARGET = 0.5  # [1/s] gain from the distance to the target to the reference velocity, capped at SPEED
WALL_T_END = 50  # [s] simulated time of the wall runs
ROUTE_VEL_T_MAX = 200  # [s] most simulated time of the velocity tracking route run, it ends T_SETTLE after the route is done
