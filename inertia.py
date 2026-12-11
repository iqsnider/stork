import numpy as np

g = 9.81                       # m/s²
m_drone, m_payload = 16.5, 9.0  # kg
m_motor = 0.305                # kg per bare motor
r = 1.025                  # m from center to motor
f_max = 7.1 * g                # N per motor

# Regular hexagon; motors 0 and 3 lie on the roll axis.
theta = np.deg2rad([0, 60, 120, 180, 240, 300])
y = r * np.sin(theta)          # signed roll moment arms [m]

# The vertical tether adds to required lift at initial level hover.
hover_thrust = (m_drone + m_payload) * g
f_axis = (hover_thrust - 2 * f_max) / 2
f = np.array([f_axis, f_max, f_max, f_axis, 0.0, 0.0])

assert np.all((0 <= f) & (f <= f_max))
assert np.isclose(f.sum(), hover_thrust)

# Point-mass model: six coplanar motors, remaining drone mass at center.
Jxx = m_motor * np.sum(y**2)
tau_x = np.dot(y, f)
alpha_x = tau_x / Jxx

print("Motor thrusts [N]:", f.round(2))
print(f"Roll inertia:      {Jxx:.5f} kg·m²")
print(f"Roll torque:       {tau_x:.2f} N·m")
print(f"Roll acceleration: {alpha_x:.1f} rad/s²")

alpha_max = alpha_x  # rad/s²
sweep = np.deg2rad(abs(-10.0 - 10.0))

omega_peak = np.sqrt(alpha_max * sweep)  # accelerate over half the sweep
print(omega_peak, np.rad2deg(omega_peak))  # 9.62 rad/s, 551 deg/s
