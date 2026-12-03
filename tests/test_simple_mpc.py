import unittest

import numpy as np

import params
from simulation import run
from src.config import TETHER_LEN
from src.mpc_constraints import MaxAcceleration, MaxPayloadVelocity
from src.mpc_controller import MPCSettings, MPCSolveError, NonlinearMPC
from src.nonlinear_model import payload_state


START_STATE = np.r_[params.A, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)]
END_STATE = np.r_[params.B, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)]


class SimpleMPCTests(unittest.TestCase):
    def test_direct_transfer_settles_and_respects_speed_at_every_physics_step(self) -> None:
        result = run()
        times, states = result["t"], result["x"]
        positions, velocities = payload_state(states)
        goal = payload_state(END_STATE[None, :])[0][0]
        np.testing.assert_array_equal(states[0], START_STATE)
        self.assertAlmostEqual(times[-1], 20.0)
        self.assertTrue(np.isfinite(states).all())
        self.assertLessEqual(np.linalg.norm(velocities, axis=1).max(), params.MAX_PAYLOAD_SPEED + 1e-6)
        self.assertTrue(np.all(np.abs(result["u"]) <= np.array(params.MAX_ACCELERATION) + 1e-6))
        self.assertGreater(np.linalg.norm(velocities, axis=1).max(), 0.9)
        self.assertLess(np.linalg.norm(positions[-1] - goal), 0.05)
        self.assertLess(np.linalg.norm(velocities[-1]), 0.05)
        self.assertLess(np.linalg.norm(states[-1, :3] - END_STATE[:3]), 0.05)
        self.assertLess(np.linalg.norm(states[-1, 3:6]), 0.05)
        self.assertLess(np.linalg.norm(states[-1, 12:]), 0.02)

    def test_speed_bound_includes_swing_and_three_dimensional_velocity(self) -> None:
        mpc = NonlinearMPC(MPCSettings(horizon=1, max_iterations=60), constraints=[
            MaxPayloadVelocity(1), MaxAcceleration((2, 2, 3)),
        ])
        for kind in ("swing", "vertical", "diagonal"):
            with self.subTest(kind=kind):
                state = START_STATE.copy()
                if kind == "swing":
                    state[14] = 0.2  # Stationary drone, payload speed 9.6 * 0.2 m/s.
                elif kind == "vertical":
                    state[5] = 1.1
                else:
                    state[3:6] = 0.7  # Each component < 1, but the norm exceeds 1.
                with self.assertRaises(MPCSolveError):
                    mpc.solve(state, END_STATE)
                self.assertIsNone(mpc.last_solution)

    def test_invalid_speed_limit(self) -> None:
        for limit in (0, -1, np.nan, np.inf):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                MaxPayloadVelocity(limit)


if __name__ == "__main__":
    unittest.main()
