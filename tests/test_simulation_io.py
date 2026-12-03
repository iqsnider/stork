import tempfile
import unittest
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import params
from simulation import run
from src.config import TETHER_LEN
from src.nonlinear_model import payload_state
from src.simulation_log import (
    ACCELERATION_COLUMNS, GOAL_COLUMNS, PAYLOAD_COLUMNS, STATE_COLUMNS,
    columns, read_log, save_result,
)


START_STATE = np.r_[params.A, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)]


class RecordingMPC:
    def __init__(self):
        self.calls = []

    def solve(self, state):
        self.calls.append(state.copy())
        return np.array([.1 * len(self.calls), 0, 0])


class SimulationIOTests(unittest.TestCase):
    def test_csv_round_trip_full_state_inputs_and_update_schedule(self):
        controller = RecordingMPC()
        initial = START_STATE.copy()
        initial[3:6] = [.1, -.05, 0]
        initial[12:16] = [.02, -.01, .005, .001]
        with (patch("simulation.MPC", return_value=controller) as constructor,
              patch.object(params, "DT_MPC", .01)):
            result = run(start_state=initial, duration=.03)
        goal = constructor.call_args.args[0]
        np.testing.assert_array_equal(goal, np.r_[params.B, params.PAYLOAD_HEIGHT + TETHER_LEN, np.zeros(13)])
        self.assertTrue(all(isinstance(value, np.ndarray) and len(value) == 7 for value in result.values()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            save_result(result, path)
            data = read_log(path)
        self.assertEqual(len(controller.calls), 3)
        self.assertEqual(len(data), 7)
        np.testing.assert_allclose(data["time_s"], np.arange(7) * .005)
        states = columns(data, STATE_COLUMNS)
        np.testing.assert_array_equal(states[0], initial)  # run() must not mutate caller state.
        np.testing.assert_array_equal(states, result["x"])
        np.testing.assert_array_equal(controller.calls[0], initial)
        np.testing.assert_array_equal(controller.calls[1], states[2])
        np.testing.assert_allclose(columns(data, GOAL_COLUMNS), result["goal"])
        np.testing.assert_allclose(columns(data, PAYLOAD_COLUMNS), np.column_stack(payload_state(states)))
        np.testing.assert_allclose(columns(data, PAYLOAD_COLUMNS), result["payload"])
        np.testing.assert_array_equal(data["controller_updated"], [0, 1, 0, 1, 0, 1, 0])
        np.testing.assert_allclose(columns(data, ACCELERATION_COLUMNS)[:, 0], [0, .1, .1, .2, .2, .3, .3])
        self.assertTrue(np.all(data["controller"] == "mpc"))
        self.assertTrue(np.all(data["payload_speed_limit_enforced"]))
        self.assertTrue(np.all(data["waypoint_index"] == 1))
        self.assertTrue(np.all(data["controller_time_s"][~result["updated"]] == 0))

    def test_run_reads_endpoint_settings_and_keeps_fixed_height(self):
        with (patch.object(params, "A", [1., 2.]), patch.object(params, "B", [4., 6.]),
              patch.object(params, "PAYLOAD_HEIGHT", 8.)):
            result = run(controller="pd", duration=.005)
        np.testing.assert_allclose(result["payload"][0], [1, 2, 8, 0, 0, 0])
        np.testing.assert_allclose(result["goal"], [[4, 6, 8], [4, 6, 8]])

    def test_pd_controller_can_run_and_log(self):
        result = run(controller="pd", duration=.1)
        self.assertTrue(np.all(result["controller"] == "pd"))
        self.assertFalse(result["speed_limit_enforced"].any())
        self.assertTrue(np.isfinite(result["x"]).all())
        self.assertGreater(result["u"][-1, 0], 0)

    def test_invalid_controller_timing_and_commands(self):
        with patch.object(params, "DT_MPC", .007), self.assertRaises(ValueError):
            run(controller="pd", duration=.01)
        with patch("simulation.MPC") as constructor, self.assertRaises(ValueError):
            constructor.return_value.solve.return_value = np.array([np.nan, 0, 0])
            run(duration=.01)

    def test_read_log_rejects_time_reversal_and_missing_columns(self):
        result = run(controller="pd", duration=.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            result["t"][-1] = 0
            save_result(result, path)
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                read_log(path)
            path.write_text("time_s,other\n0,1\n")
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_log(path)

    def test_csv_plot_uses_logged_speed_limit(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plot_simout import plot_log

        result = run(controller="pd", duration=.02)
        with tempfile.TemporaryDirectory() as directory:
            path = save_result(result, Path(directory) / "run.csv")
            data = read_log(path)
            fig = plot_log(data)
            self.assertEqual(len(fig.axes), 8)
            self.assertIn("not enforced", fig.axes[1].lines[1].get_label())
            fig.savefig(Path(directory) / "plot.png")
            plt.close(fig)

    def test_replay_clock_pause_seek_speed_and_end(self):
        from visualize import SimulationViewer

        viewer = SimulationViewer.__new__(SimulationViewer)
        viewer.times = np.array([0., 20.])
        viewer.start_time = 0.
        viewer.end_time = 20.
        viewer.playhead = 0.
        viewer.playing = False
        viewer.actions = SimpleQueue()
        viewer.speed = SimpleNamespace(value=1.)
        viewer.play_button = SimpleNamespace(label="Play")
        viewer.actions.put(("play", None))
        viewer.advance(10.)  # Clicking Play doesn't consume old elapsed time.
        self.assertEqual(viewer.playhead, 0.)
        viewer.advance(2.)
        self.assertEqual(viewer.playhead, 2.)
        viewer.actions.put(("play", None))
        viewer.advance(.1)
        viewer.advance(5.)
        self.assertEqual(viewer.playhead, 2.)
        viewer.actions.put(("seek", 8.))
        viewer.advance(.1)
        self.assertEqual(viewer.playhead, 8.)
        viewer.speed.value = 2.
        viewer.actions.put(("play", None))
        viewer.advance(0.)
        viewer.advance(1.)
        self.assertEqual(viewer.playhead, 10.)
        viewer.advance(10.)
        self.assertEqual(viewer.playhead, 20.)
        self.assertFalse(viewer.playing)
        viewer.actions.put(("seek", -1.))
        viewer.advance(0.)
        self.assertEqual(viewer.playhead, 0.)
        viewer.actions.put(("seek", 25.))
        viewer.advance(0.)
        self.assertEqual(viewer.playhead, 20.)

    def test_replay_camera_keeps_recorded_scene_center_as_look_at(self):
        from visualize import SimulationViewer

        class Camera:
            """Viser camera position changes translate its look-at point too."""
            def __init__(self, position):
                self._position = np.array(position, dtype=float)
                self.look_at = np.zeros(3)

            @property
            def position(self):
                return self._position

            @position.setter
            def position(self, value):
                self.look_at = self.look_at + value - self._position
                self._position = np.asarray(value)

        viewer = SimulationViewer.__new__(SimulationViewer)
        viewer.states = np.zeros((2, 16))
        viewer.states[:, :3] = [[0, 0, 12.6], [5, 0, 12.6]]
        viewer.payloads = np.array([[0, 0, 3, 0, 0, 0], [5, 0, 3, 0, 0, 0]])
        viewer.goals = np.array([[5, 0, 3], [5, 0, 3]])
        center = np.array([2.5, 0, 7.8])
        for initial_position in ((3, -3, 3), (20, 10, 5)):
            camera = Camera(initial_position)
            viewer._connect(SimpleNamespace(camera=camera))
            np.testing.assert_allclose(camera.look_at, center)
            np.testing.assert_allclose(camera.position, center + 12 * np.array([1.1, -1.5, .65]))
            np.testing.assert_allclose(camera.up_direction, [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
