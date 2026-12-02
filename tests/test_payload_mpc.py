import contextlib
import io
import json
from queue import SimpleQueue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import main
from src.hover_simulation import HoverSimulation
from src.payload_mpc import PayloadWaypointMPC, payload_mpc_settings
from src.perception import RangeLidar
from src.viser_viewer import ViserHoverViewer


class PayloadMotionTests(unittest.TestCase):
    def test_transfer_cruises_at_one_metre_per_second_and_settles(self) -> None:
        mpc = PayloadWaypointMPC(payload_mpc_settings(horizon=30))
        sim = HoverSimulation([0, 0, 12.6], outer_loop=mpc)
        sim.set_payload_goal([8, 0])
        cruise_speeds = []
        for _ in range(3600):  # 18 seconds includes acceleration, cruise, braking, settling.
            sim.step()
            if 4 < sim.time < 7:
                cruise_speeds.append(np.linalg.norm(sim.payload_velocity[:2]))
        self.assertGreater(np.mean(cruise_speeds), 0.9)
        self.assertLess(np.mean(cruise_speeds), 1.1)
        self.assertLess(np.linalg.norm(sim.payload_goal_error), 0.02)
        self.assertLess(np.linalg.norm(sim.payload_velocity), 0.02)
        self.assertLess(np.linalg.norm(sim.state[3:6]), 0.03)
        self.assertLess(np.linalg.norm(sim.state[12:]), 0.01)
        self.assertTrue(sim.payload_settled)

    def test_moving_swinging_start_and_retarget_preserve_state_and_height(self) -> None:
        mpc = PayloadWaypointMPC(payload_mpc_settings(horizon=30))
        lidar = RangeLidar(np.array([[0, 0, 0], [1, 1, 2]]), radius=20)
        sim = HoverSimulation([0, 0, 12.6], outer_loop=mpc, lidar=lidar)
        sim.state[3:6] = [0.4, -0.2, 0.1]
        sim.state[12:] = [0.2, -0.15, 0.12, -0.06]
        self.assertGreater(np.linalg.norm(sim.payload_velocity[:2]), mpc.cruise_speed)
        initial = sim.state.copy()
        sim.set_payload_goal([6, 3])
        np.testing.assert_array_equal(sim.state, initial)
        self.assertAlmostEqual(sim.payload_goal[2], sim.payload_position[2])
        reference = mpc.payload_reference(sim.state)
        np.testing.assert_allclose(reference[0, :6], np.r_[sim.payload_position, sim.payload_velocity])
        np.testing.assert_allclose(reference[1:, 2], sim.payload_goal[2])
        sim.step()
        np.testing.assert_allclose(mpc.last_solution.states[0], initial, atol=1e-7)
        for _ in range(999):
            sim.step()
        before, time_before, scans_before = sim.state.copy(), sim.time, lidar.scan_count
        previous_input = sim.acceleration.copy()
        sim.set_payload_goal([-1, 4])
        np.testing.assert_array_equal(sim.state, before)
        np.testing.assert_array_equal(sim.acceleration, previous_input)
        self.assertEqual(sim.time, time_before)
        self.assertEqual(lidar.scan_count, scans_before)
        fixed_height = sim.payload_goal[2]
        for _ in range(3400):
            sim.step()
        self.assertEqual(sim.payload_goal[2], fixed_height)
        self.assertLess(np.linalg.norm(sim.payload_goal_error), 0.03)
        self.assertLess(np.linalg.norm(sim.payload_velocity), 0.02)
        self.assertLess(np.linalg.norm(sim.state[12:]), 0.01)
        self.assertTrue(sim.payload_settled)
        sim.reset()
        self.assertIsNone(sim.payload_goal)


class PayloadCommandTests(unittest.TestCase):
    def test_bad_goal_and_speed_leave_controller_usable(self) -> None:
        mpc = PayloadWaypointMPC(payload_mpc_settings(horizon=1))
        state = np.zeros(16)
        state[2] = 12.6
        for xy in ([1, 2, 3], [float("nan"), 2]):
            with self.assertRaises(ValueError):
                mpc.set_payload_goal(state, xy)
        for speed in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                mpc.cruise_speed = speed
        mpc.set_payload_goal(state, [1, 2])
        np.testing.assert_allclose(mpc.payload_goal, [1, 2, 3])
        with self.assertRaises(ValueError):
            HoverSimulation([0, 0, 12.6]).set_payload_goal([1, 2])

    def test_viser_execute_retarget_hold_and_hover_actions_do_not_reset(self) -> None:
        mpc = PayloadWaypointMPC(payload_mpc_settings(horizon=1))
        sim = HoverSimulation([0, 0, 12.6], outer_loop=mpc)
        sim.state[3:6] = [0.2, 0.1, 0.05]
        sim.state[12:] = [0.1, -0.1, 0.03, 0.02]
        sim.time = 4.5
        viewer = ViserHoverViewer.__new__(ViserHoverViewer)
        viewer.simulation = sim
        viewer.actions = SimpleQueue()
        viewer.goal_xy_input = SimpleNamespace(value=(5, 6))
        viewer.payload_speed_input = SimpleNamespace(value=1.0)
        viewer.mission_message = SimpleNamespace(content="")
        before = sim.state.copy()
        viewer.actions.put(("payload_execute", None))
        self.assertFalse(viewer.process_actions())
        np.testing.assert_array_equal(sim.state, before)
        self.assertEqual(sim.time, 4.5)
        np.testing.assert_allclose(sim.payload_goal[:2], [5, 6])
        viewer.goal_xy_input.value = (-2, 3)
        viewer.actions.put(("payload_execute", None))
        viewer.process_actions()
        np.testing.assert_allclose(sim.payload_goal[:2], [-2, 3])
        viewer.actions.put(("payload_hold", None))
        viewer.process_actions()
        np.testing.assert_allclose(sim.payload_goal, sim.payload_position)
        viewer.actions.put(("target", (1, 2, 13)))
        viewer.process_actions()
        self.assertIsNone(sim.payload_goal)
        np.testing.assert_array_equal(sim.state, before)
        np.testing.assert_allclose(sim.target, [1, 2, 13])

    def test_cli_executes_payload_xy_at_start_height_not_destination_height(self) -> None:
        # Different ground heights must affect preview only, not the executed payload Z.
        points = np.array([[0, 0, 0], [2, 0, -2]], dtype=float)
        environment = SimpleNamespace(points=points, source_count=2, origin=np.zeros(3), target=None)
        output = io.StringIO()
        with patch.object(main, "load_excavation", return_value=environment), contextlib.redirect_stdout(output):
            main.main(["--controller", "mpc", "--execute", "--headless", "--duration", "0.1",
                       "--start-xy", "0", "0", "--goal-xy", "2", "0", "--mpc-horizon", "2"])
        report = json.loads(output.getvalue()[output.getvalue().index("{\n"):])
        np.testing.assert_allclose(report["payload_goal_m"], [2, 0, 3])
        self.assertAlmostEqual(report["goal_ground_m"][2], -2)
        self.assertGreater(report["time_s"], 0)
        self.assertIsNotNone(report["solver_time_median_s"])

    def test_cli_rejects_execute_with_pd(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main.main(["--controller", "pd", "--execute"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
