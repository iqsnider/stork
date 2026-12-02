import tempfile
import unittest
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np

from simulation import Simulation, START_STATE
from src.nonlinear_model import payload_state
from src.simulation_log import ACCELERATION_COLUMNS, PAYLOAD_COLUMNS, STATE_COLUMNS, columns, read_log


class RecordingController:
    period = .01

    def reset(self):
        self.calls = []

    def compute_acceleration(self, state, target):
        self.calls.append((state.copy(), target.copy()))
        return np.array([.1 * len(self.calls), 0, 0])


class SimulationIOTests(unittest.TestCase):
    def test_csv_round_trip_full_state_inputs_and_update_schedule(self):
        controller = RecordingController()
        initial = START_STATE.copy()
        initial[3:6] = [.1, -.05, 0]
        initial[12:16] = [.02, -.01, .005, .001]
        sim = Simulation(controller, start_state=initial, duration=.03)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            with self.assertRaises(ValueError):
                sim.save(path)
            self.assertFalse(path.exists())
            sim.run().save(path)
            data = read_log(path)
        self.assertEqual(len(controller.calls), 3)
        self.assertEqual(len(data), 7)
        np.testing.assert_allclose(data["time_s"], np.arange(7) * .005)
        states = columns(data, STATE_COLUMNS)
        np.testing.assert_array_equal(states[0], initial)
        np.testing.assert_array_equal(states[-1], sim.state)
        np.testing.assert_allclose(columns(data, PAYLOAD_COLUMNS), np.column_stack(payload_state(states)))
        np.testing.assert_array_equal(data["controller_updated"], [0, 1, 0, 1, 0, 1, 0])
        np.testing.assert_allclose(columns(data, ACCELERATION_COLUMNS)[:, 0], [0, .1, .1, .2, .2, .3, .3])
        self.assertTrue(np.all(data["controller"] == "RecordingController"))
        self.assertFalse(np.any(data["payload_speed_limit_enforced"]))

    def test_waypoint_advance_preserves_simulation_state(self):
        controller = RecordingController()
        sim = Simulation(controller, waypoints=[[0, 0, 3], [0, 0, 3], [1, 2, 4]], duration=.005)
        sim.step()
        self.assertEqual(sim.waypoint_index, 2)
        self.assertAlmostEqual(sim.time, .005)
        np.testing.assert_array_equal(controller.calls[0][0], START_STATE)
        np.testing.assert_allclose(controller.calls[0][1][:3], [1, 2, 13.6])
        self.assertEqual(sim.rows[-1]["waypoint_index"], 2)

    def test_pd_controller_can_run_and_log(self):
        sim = Simulation(controller_name="pd", duration=.1).run()
        self.assertEqual(sim.controller_name, "pd")
        self.assertFalse(sim.speed_limit_enforced)
        self.assertTrue(np.isfinite(sim.state).all())
        self.assertGreater(sim.acceleration[0], 0)

    def test_invalid_controller_timing_and_commands(self):
        controller = RecordingController()
        controller.period = .007
        with self.assertRaises(ValueError):
            Simulation(controller)
        controller.period = .01
        controller.compute_acceleration = lambda state, target: np.array([np.nan, 0, 0])
        with self.assertRaises(ValueError):
            Simulation(controller, duration=.01).run()

    def test_read_log_rejects_time_reversal_and_missing_columns(self):
        sim = Simulation(controller_name="pd", duration=.01).run()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            sim.rows[-1]["time_s"] = 0
            sim.save(path)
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

        sim = Simulation(controller_name="pd", duration=.02).run()
        with tempfile.TemporaryDirectory() as directory:
            path = sim.save(Path(directory) / "run.csv")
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
