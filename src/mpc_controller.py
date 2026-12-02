"""Nonlinear, acceleration-command MPC using CasADi Opti and IPOPT."""

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import casadi as ca
import numpy as np

from .mpc_constraints import MPCConstraint, MaxAcceleration, MaxVelocity, StateConstraint
from .mpc_model import AccelerationPredictionModel


@dataclass(frozen=True)
class MPCSettings:
    horizon: int = 25
    period: float = 0.1
    integration_dt: float = 0.005
    # [position(3), velocity(3), attitude(3), body rates(3), swing(2), swing rates(2)]
    state_weights: tuple = (8, 8, 12, 2, 2, 3, 0.5, 0.5, 0.1, 0.05, 0.05, 0.05, 30, 30, 5, 5)
    input_weights: tuple = (0.15, 0.15, 0.15)
    delta_input_weights: tuple = (0.5, 0.5, 0.5)
    terminal_weight: float = 5.0
    max_iterations: int = 300
    tolerance: float = 1e-6
    terminal_state_weights: tuple | None = None

    def __post_init__(self) -> None:
        for name in ("horizon", "max_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("period", "integration_dt", "terminal_weight", "tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for name, size in (("state_weights", 16), ("input_weights", 3), ("delta_input_weights", 3)):
            weights = np.asarray(getattr(self, name), dtype=float)
            if weights.shape != (size,) or not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError(f"{name} must contain {size} finite, nonnegative weights.")
        if self.terminal_state_weights is not None:
            weights = np.asarray(self.terminal_state_weights, dtype=float)
            if weights.shape != (16,) or not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("terminal_state_weights must contain 16 finite, nonnegative weights.")


@dataclass(frozen=True)
class MPCSolution:
    """Predictions in time-major order, in the plant's state convention."""

    states: np.ndarray  # (N + 1, 16)
    accelerations: np.ndarray  # (N, 3), excluding gravity
    objective: float
    status: str
    iterations: int
    solve_time: float

    @property
    def acceleration(self) -> np.ndarray:
        return self.accelerations[0].copy()


class MPCSolveError(RuntimeError):
    """No feasible command was returned; the caller must decide how to recover."""


class NonlinearMPC:
    """Full-state nonlinear MPC with acceleration as its only decision input.

    ``compute_acceleration`` tracks a drone position with zero remaining-state
    references. ``solve`` also accepts a (16,) setpoint or (N+1, 16) trajectory.
    State constraints include initial and terminal nodes; an initially violated
    hard constraint can make the problem infeasible. No failed iterate is used
    as a control command. The most recent successful trajectory is shifted to
    initialize the next solve.
    """

    def __init__(self, settings: MPCSettings | None = None,
                 constraints: Sequence[MPCConstraint] | None = None,
                 model: AccelerationPredictionModel | None = None) -> None:
        self.settings = settings if settings is not None else MPCSettings()
        self.period = self.settings.period
        self.model = model if model is not None else AccelerationPredictionModel(
            self.period, self.settings.integration_dt)
        if not np.isclose(self.model.period, self.period) or not np.isclose(
                self.model.integration_dt, self.settings.integration_dt):
            raise ValueError("Prediction model timing must match MPC settings.")
        self.constraints = tuple(constraints) if constraints is not None else (
            MaxVelocity(3.0), MaxAcceleration((2.0, 2.0, 3.0)))

        self.opti = opti = ca.Opti()
        n = self.settings.horizon
        self.states = states = opti.variable(self.model.nx, n + 1)
        self.accelerations = accelerations = opti.variable(self.model.nu, n)
        self._initial_state = opti.parameter(self.model.nx)
        self._reference = opti.parameter(self.model.nx, n + 1)
        self._previous_acceleration = opti.parameter(self.model.nu)
        opti.subject_to(states[:, 0] == self._initial_state)

        q = ca.DM(self.settings.state_weights)
        r = ca.DM(self.settings.input_weights)
        s = ca.DM(self.settings.delta_input_weights)
        cost = 0
        for k in range(n):
            opti.subject_to(states[:, k + 1] == self.model.step(states[:, k], accelerations[:, k]))
            error = self._tracking_error(states[:, k], self._reference[:, k])
            previous = self._previous_acceleration if k == 0 else accelerations[:, k - 1]
            delta = accelerations[:, k] - previous
            cost += self.period * (ca.dot(q, error**2)
                                   + ca.dot(r, accelerations[:, k]**2) + ca.dot(s, delta**2))
        terminal_error = self._tracking_error(states[:, -1], self._reference[:, -1])
        terminal_q = q if self.settings.terminal_state_weights is None else ca.DM(self.settings.terminal_state_weights)
        cost += self.settings.terminal_weight * ca.dot(terminal_q, terminal_error**2)
        opti.minimize(cost)

        # Stay away from the Euler-pitch and tether-angle coordinate singularities.
        StateConstraint(lambda x: x[[7, 13]], -1.2, 1.2).apply(opti, states, accelerations, self.model)
        for constraint in self.constraints:
            constraint.apply(opti, states, accelerations, self.model)
        opti.solver("ipopt", {"print_time": False, "expand": True}, {
            "print_level": 0, "sb": "yes", "max_iter": self.settings.max_iterations,
            "tol": self.settings.tolerance, "bound_relax_factor": 0.0,
        })
        self.reset()

    def _tracking_error(self, state, reference):
        """Override the tracked output while retaining the full-state dynamics."""
        return state - reference

    def reset(self) -> None:
        self.last_solution: MPCSolution | None = None
        self._last_acceleration = np.zeros(3)

    def _reference_array(self, reference) -> np.ndarray:
        reference = np.asarray(reference, dtype=float)
        n = self.settings.horizon
        if reference.shape == (3,):
            target = np.zeros(16)
            target[:3] = reference
            reference = target
        if reference.shape == (16,):
            reference = np.tile(reference, (n + 1, 1))
        if reference.shape != (n + 1, 16) or not np.isfinite(reference).all():
            raise ValueError("Reference must be finite with shape (3,), (16,), or (N+1, 16).")
        return reference

    def solve(self, state, reference, previous_acceleration=None) -> MPCSolution:
        state = np.asarray(state, dtype=float)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("MPC requires a finite 16-state estimate.")
        reference = self._reference_array(reference)
        previous = self._last_acceleration if previous_acceleration is None else np.asarray(
            previous_acceleration, dtype=float)
        if previous.shape != (3,) or not np.isfinite(previous).all():
            raise ValueError("Previous acceleration must be a finite three-vector.")
        opti = self.opti
        opti.set_value(self._initial_state, state)
        opti.set_value(self._reference, reference.T)
        opti.set_value(self._previous_acceleration, previous)

        n = self.settings.horizon
        if self.last_solution is None:
            inputs = np.tile(previous, (n, 1))
        else:
            inputs = np.vstack((self.last_solution.accelerations[1:], self.last_solution.accelerations[-1]))
        # Roll out from the measured state so the initial guess satisfies dynamics.
        predicted = np.empty((n + 1, 16))
        predicted[0] = state
        for k in range(n):
            predicted[k + 1] = np.asarray(self.model.step(predicted[k], inputs[k])).ravel()
        opti.set_initial(self.states, predicted.T)
        opti.set_initial(self.accelerations, inputs.T)

        started = perf_counter()
        try:
            solution = opti.solve()
        except RuntimeError as error:
            # Do not let a failed iterate or an old solution look like a new command.
            self.last_solution = None
            raise MPCSolveError(f"Nonlinear MPC solve failed: {error}") from error
        stats = solution.stats()
        result = MPCSolution(
            states=np.asarray(solution.value(self.states)).reshape(16, n + 1).T.copy(),
            accelerations=np.asarray(solution.value(self.accelerations)).reshape(3, n).T.copy(),
            objective=float(solution.value(opti.f)), status=stats["return_status"],
            iterations=int(stats["iter_count"]), solve_time=perf_counter() - started,
        )
        self.last_solution = result
        self._last_acceleration = result.acceleration
        return result

    def compute_acceleration(self, state, target) -> np.ndarray:
        return self.solve(state, target).acceleration
