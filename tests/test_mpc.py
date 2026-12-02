import unittest

import casadi as ca
import numpy as np

from src.hover_simulation import HoverSimulation
from src.inner_loop_controller import ArduPilotFlightController
from src.mpc_constraints import MaxAcceleration, MaxVelocity, PayloadClearance, StateConstraint
from src.mpc_controller import MPCSettings, MPCSolveError, NonlinearMPC
from src.mpc_model import AccelerationPredictionModel
from src.nonlinear_model import nonlinear_ode, payload_state


def hover_state():
    state = np.zeros(16)
    state[2] = 12.6
    return state


class PredictionTests(unittest.TestCase):
    def test_symbolic_model_matches_plant_and_inner_loop_off_equilibrium(self) -> None:
        inner = ArduPilotFlightController(tau_phi=0.25)
        model = AccelerationPredictionModel(inner_loop=inner)
        rng = np.random.default_rng(42)
        for _ in range(10):
            state = hover_state() + rng.normal(0, 0.1, 16)
            acceleration = rng.normal(0, 0.3, 3)
            derivative = nonlinear_ode(state, inner.compute_u(state, acceleration, 0.0))
            np.testing.assert_allclose(np.asarray(model.derivative(state, acceleration)).ravel(), derivative, atol=1e-12)
            np.testing.assert_allclose(np.asarray(model.payload_position(state)).ravel(),
                                       payload_state(state[None, :])[0][0], atol=1e-12)
            np.testing.assert_allclose(np.asarray(model.payload_velocity(state)).ravel(),
                                       payload_state(state[None, :])[1][0], atol=1e-12)
            expected = state.copy()
            for _ in range(20):
                expected += 0.005 * nonlinear_ode(expected, inner.compute_u(expected, acceleration, 0.0))
            np.testing.assert_allclose(np.asarray(model.step(state, acceleration)).ravel(), expected, atol=1e-12)

        x, u = ca.MX.sym("x", 16), ca.MX.sym("u", 3)
        jacobian = ca.Function("step_jacobian", [x, u], [ca.jacobian(model.step(x, u), u)])
        numerical = np.column_stack([
            (np.asarray(model.step(state, acceleration + np.eye(3)[i]*1e-6)).ravel()
             - np.asarray(model.step(state, acceleration - np.eye(3)[i]*1e-6)).ravel()) / 2e-6
            for i in range(3)
        ])
        np.testing.assert_allclose(np.asarray(jacobian(state, acceleration)), numerical, atol=1e-8)

    def test_outer_loop_commands_are_held_and_reset(self) -> None:
        class Controller:
            period = 0.1

            def reset(self):
                self.calls = 0

            def compute_acceleration(self, state, target):
                self.calls += 1
                return np.array([0.3, 0, 0])

        controller = Controller()
        sim = HoverSimulation([0, 0, 12.6], outer_loop=controller)
        model = AccelerationPredictionModel()
        initial = sim.state.copy()
        initial_control = sim.control.copy()
        for _ in range(20):
            sim.step()
        self.assertEqual(controller.calls, 1)
        self.assertFalse(np.allclose(initial_control, sim.control))  # Inner loop kept updating.
        np.testing.assert_allclose(sim.state, np.asarray(model.step(initial, [0.3, 0, 0])).ravel(), atol=1e-12)
        sim.step()
        self.assertEqual(controller.calls, 2)
        sim.reset()
        self.assertEqual(controller.calls, 1)


class OptimizationTests(unittest.TestCase):
    def test_hover_and_single_interval_reference(self) -> None:
        mpc = NonlinearMPC(MPCSettings(horizon=1))
        state = hover_state()
        result = mpc.solve(state, np.tile(state, (2, 1)))
        np.testing.assert_allclose(result.acceleration, 0, atol=1e-6)
        np.testing.assert_allclose(result.states, np.tile(state, (2, 1)), atol=1e-6)
        self.assertEqual(result.accelerations.shape, (1, 3))
        self.assertTrue(np.isfinite(result.objective))
        mpc.reset()
        self.assertIsNone(mpc.last_solution)

    def test_velocity_input_and_custom_altitude_bounds(self) -> None:
        mpc = NonlinearMPC(MPCSettings(horizon=12), constraints=[
            MaxVelocity(0.3), MaxAcceleration((0.4, 0.5, 0.6)),
            StateConstraint(lambda x: x[2], 12.0, 12.8),
        ])
        state = hover_state()
        result = mpc.solve(state, [2, 0, 14])
        self.assertGreater(result.acceleration[0], 0.1)
        self.assertLessEqual(np.linalg.norm(result.states[:, 3:6], axis=1).max(), 0.3 + 1e-6)
        self.assertTrue(np.all(np.abs(result.accelerations) <= np.array([0.4, 0.5, 0.6]) + 1e-6))
        self.assertLessEqual(result.states[:, 2].max(), 12.8 + 1e-6)
        self.assertGreaterEqual(result.states[:, 2].min(), 12.0 - 1e-6)
        for k, command in enumerate(result.accelerations):
            expected = np.asarray(mpc.model.step(result.states[k], command)).ravel()
            np.testing.assert_allclose(result.states[k + 1], expected, atol=1e-6)

    def test_payload_clearance_and_map_parameter_update(self) -> None:
        points = np.array([[0, 0, 4], [1, 0, 3]], dtype=float)
        clearance = PayloadClearance(points, minimum_distance=0.6)
        mpc = NonlinearMPC(MPCSettings(horizon=12), constraints=[
            MaxVelocity(3), MaxAcceleration(3), clearance,
        ])
        state = hover_state()
        result = mpc.solve(state, [0, 0, 13.6])
        payload = payload_state(result.states)[0]
        distances = np.linalg.norm(payload[:, None, :] - points[None, :, :], axis=2)
        self.assertGreaterEqual(distances.min(), 0.6 - 1e-6)
        self.assertAlmostEqual(payload[-1, 2], 3.4, places=4)
        points[0, 2] = 4.4
        clearance.set_points(points)
        updated = mpc.solve(state, [0, 0, 13.6], previous_acceleration=np.zeros(3))
        self.assertGreater(updated.states[-1, 2], result.states[-1, 2] + 0.2)
        payload = payload_state(updated.states)[0]
        self.assertGreaterEqual(np.linalg.norm(payload[:, None, :] - points[None, :, :], axis=2).min(), 0.6 - 1e-6)
        with self.assertRaisesRegex(ValueError, "point count"):
            clearance.set_points(np.zeros((3, 3)))

    def test_infeasibility_does_not_return_a_command(self) -> None:
        mpc = NonlinearMPC(MPCSettings(horizon=3, max_iterations=80), constraints=[MaxVelocity(0.2)])
        state = hover_state()
        mpc.solve(state, state[:3])
        state[3] = 1.0  # The measured initial speed violates a hard constraint.
        with self.assertRaises(MPCSolveError):
            mpc.compute_acceleration(state, state[:3])
        self.assertIsNone(mpc.last_solution)

    def test_closed_loop_reaches_a_new_target(self) -> None:
        mpc = NonlinearMPC(MPCSettings(horizon=15))
        sim = HoverSimulation([0, 0, 12.6], outer_loop=mpc)
        sim.target[0] = 0.5
        for _ in range(600):
            sim.step()
        self.assertLess(sim.position_error, 0.03)
        self.assertLess(np.linalg.norm(sim.state[3:6]), 0.02)
        sim.reset()
        np.testing.assert_allclose(sim.acceleration, 0, atol=1e-6)

    def test_invalid_inputs_fail_before_solving(self) -> None:
        with self.assertRaises(ValueError):
            MPCSettings(horizon=0)
        with self.assertRaises(ValueError):
            MPCSettings(state_weights=(1, 2))
        with self.assertRaises(ValueError):
            AccelerationPredictionModel(period=0.103)
        with self.assertRaises(ValueError):
            MaxAcceleration((1, -1, 1))
        with self.assertRaises(ValueError):
            MaxVelocity(float("nan"))
        mpc = NonlinearMPC(MPCSettings(horizon=1))
        with self.assertRaises(ValueError):
            mpc.solve(np.zeros(10), [0, 0, 12])
        with self.assertRaises(ValueError):
            mpc.solve(hover_state(), [0, float("nan"), 12])


if __name__ == "__main__":
    unittest.main()
