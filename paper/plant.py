"""
18 state nonlinear plant with the ArduPilot style inner loop, only for simulation
"""
import params

import numpy as np


def T_IB(phi, theta, psi):
    """
    Rotation to the inertial frame from the body frame
    """
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    sy, cy = np.sin(psi), np.cos(psi)

    T = np.array([[ct*cy, sp*st*cy - cp*sy, cp*st*cy + sp*sy],
                 [ct*sy, sp*st*sy + cp*cy, cp*st*sy - sp*cy],
                 [-st, sp*ct, cp*ct]])

    return T


def nonlinear_thrust_ode(x, u):
    """
    Only for the simulation of the drone dynamics.
    Slung-payload with a spring-damper tether model, the drone is driven by thrust and body moments.
    x = [p_D, v_D, p_L, v_L, phi, theta, psi, p, q, r], u = [C_Sigma, n1, n2, n3]
    """
    # states
    p_D = x[0:3]  # drone position
    v_D = x[3:6]  # drone velocity
    p_L = x[6:9]  # payload position
    v_L = x[9:12]  # payload velocity
    phi, theta, psi = x[12:15]  # drone euler angles
    Omega = x[15:18]  # drone body angular velocity
    p, q, r = Omega

    # low-level control input
    C_Sigma = u[0]  # total thrust
    n = np.array(u[1:4])  # body moments

    # springer damper tension along the tether
    r_cable = p_D - p_L
    r_norm = np.linalg.norm(r_cable)
    r_hat = r_cable/r_norm
    F_spring = params.k_T*(r_norm - params.TETHER_LEN) + params.c_T*np.dot(v_D - v_L, r_hat)

    # helper vector
    e_3B = np.array([0, 0, 1])

    # translational dynamics, the tension pulls the drone and payload toward each other
    dp_D = v_D
    dv_D = ((C_Sigma/params.MASS_DRONE)*T_IB(phi, theta, psi)@e_3B - np.array([0, 0, params.GRAVITY])
            - (F_spring/params.MASS_DRONE)*r_hat)
    dp_L = v_L
    dv_L = (F_spring/params.MASS_PAYLOAD)*r_hat - np.array([0, 0, params.GRAVITY])

    # euler rates
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    deuler = np.array([p + (sp*q + cp*r)*st/ct,
                       cp*q - sp*r,
                       (sp*q + cp*r)/ct])

    # rigid body rotation
    dOmega = np.linalg.solve(params.J, n - np.cross(Omega, params.J@Omega))

    xdot = np.concatenate([dp_D, dv_D, dp_L, dv_L, deuler, dOmega])

    return xdot


def arduPilotFlightController(x, a_des, yaw_s):
    """
    ArduPilot style inner loop without lag, computes the thrust C_Sigma and the attitude setpoint [phi_s, theta_s, yaw_s]
    from the acceleration setpoint a_des and yaw setpoint yaw_s. The attitude is assumed to reach the setpoint instantly.
    x is the 18 state [p_D, v_D, p_L, v_L, phi, theta, psi, p, q, r]
    """
    a1, a2, a3 = a_des
    phi = x[12]
    theta = x[13]

    # thrust calculation, adds gravity and carries the drone and payload
    C_Sigma = params.MASS_TOTAL*np.sqrt(a1**2 + a2**2 + (a3 + params.GRAVITY)**2)

    # acceleration transform, small angle tilt that points the thrust along a_des
    theta_s = a1*params.MASS_TOTAL/C_Sigma
    phi_s = -a2*params.MASS_TOTAL/C_Sigma

    # tilt cap on the setpoint, the tilt is scaled down to keep its direction
    tilt_norm = np.linalg.norm([phi_s, theta_s])
    if tilt_norm > params.TILT_MAX:
        phi_s = phi_s*params.TILT_MAX/tilt_norm
        theta_s = theta_s*params.TILT_MAX/tilt_norm

    # tilt rate cap (slew limit on the acceleration essentially)
    d_tilt = np.array([phi_s - phi, theta_s - theta])
    d_max = params.TILT_RATE_MAX*params.dt_plant
    d_norm = np.linalg.norm(d_tilt)
    if d_norm > d_max:
        d_tilt = d_tilt*d_max/d_norm
    phi_s = phi + d_tilt[0]
    theta_s = theta + d_tilt[1]

    # the input
    u = np.array([C_Sigma, phi_s, theta_s, yaw_s])

    return u


def rk4(f, x, u, dt):
    """
    One Runge-Kutta 4 step with the input held constant
    """
    k1 = f(x, u)
    k2 = f(x + dt/2*k1, u)
    k3 = f(x + dt/2*k2, u)
    k4 = f(x + dt*k3, u)
    x_next = x + dt/6*(k1 + 2*k2 + 2*k3 + k4)

    return x_next


def step_plant(x, a_des, T):
    """
    Flies the 18 state plant for T seconds with the inner loop tracking the acceleration setpoint a_des.
    The attitude is set to the inner loop setpoint each step and only the thrust acts
    """
    # dt
    dt = 1/params.PLANT_FREQUENCY

    # input saturation, the horizontal command is scaled down to keep its direction
    a_des = a_des.copy()
    a_h_norm = np.linalg.norm(a_des[0:2])
    if a_h_norm > params.u_max_h:
        a_des[0:2] = a_des[0:2]*params.u_max_h/a_h_norm
    a_des[2] = np.clip(a_des[2], -params.u_max_z, params.u_max_z)

    # run plant loop
    for _ in range(round(T*params.PLANT_FREQUENCY)):

        u = arduPilotFlightController(x, a_des, 0)
        x = x.copy()
        x[12:15] = u[1:4]
        x[15:18] = 0
        x = rk4(nonlinear_thrust_ode, x, np.array([u[0], 0, 0, 0]), dt)

    return x


def hover_state(p_L):
    """
    Hovering at rest with the payload at p_L and the drone above it, tether stretched by the payload weight
    """
    x = np.zeros(18)
    x[6:9] = p_L
    x[0:3] = p_L + np.array([0, 0, params.TETHER_LEN + params.MASS_PAYLOAD*params.GRAVITY/params.k_T])

    return x
