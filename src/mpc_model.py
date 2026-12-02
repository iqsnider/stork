"""Differentiable acceleration-command prediction model for the existing plant."""

import casadi as ca
import numpy as np

from . import config
from .inner_loop_controller import ArduPilotFlightController
from .nonlinear_model import symbolic_ode


class AccelerationPredictionModel:
    """Predict all 16 states, including the existing attitude/rate inner loop.

    Acceleration commands exclude gravity and are held for ``period`` seconds.
    Euler substeps recompute inner-loop thrust/torques, matching HoverSimulation
    when ``integration_dt`` equals its physics step. Yaw remains zero.
    """

    nx = 16
    nu = 3

    def __init__(self, period=0.1, integration_dt=0.005,
                 inner_loop: ArduPilotFlightController | None = None) -> None:
        if not np.isfinite(period) or not np.isfinite(integration_dt) or min(period, integration_dt) <= 0:
            raise ValueError("Prediction period and integration_dt must be positive and finite.")
        substeps = round(period / integration_dt)
        if substeps < 1 or not np.isclose(substeps * integration_dt, period, rtol=0, atol=1e-10):
            raise ValueError("Prediction period must be an integer multiple of integration_dt.")
        self.period = float(period)
        self.integration_dt = float(integration_dt)
        self.inner_loop = inner_loop if inner_loop is not None else ArduPilotFlightController()

        state = ca.SX.sym("state", self.nx)
        acceleration = ca.SX.sym("acceleration", self.nu)
        control = self.inner_loop.symbolic_control(state, acceleration, yaw_s=0.0)
        self.derivative = ca.Function("acceleration_dynamics", [state, acceleration],
                                      [symbolic_ode(state, control)])
        next_state = state
        integration_states = []
        for _ in range(substeps):
            next_state = next_state + integration_dt * self.derivative(next_state, acceleration)
            integration_states.append(next_state)
        self.step = ca.Function("acceleration_step", [state, acceleration], [next_state])
        self.integration_states = ca.Function("acceleration_integration_states", [state, acceleration],
                                              [ca.horzcat(*integration_states)])

        ax, ay = state[12], state[13]
        direction = ca.vertcat(ca.sin(ax)*ca.cos(ay), ca.sin(ay), -ca.cos(ax)*ca.cos(ay))
        self.payload_position = ca.Function("payload_position", [state],
                                            [state[:3] + config.TETHER_LEN * direction])
        # Differentiate geometry along the kinematic state rates, not the control input.
        payload_velocity = state[3:6] + config.TETHER_LEN * ca.jacobian(direction, state) @ self.derivative(state, acceleration)
        self.payload_velocity = ca.Function("payload_velocity", [state], [payload_velocity])
