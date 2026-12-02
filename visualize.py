"""Replay a completed simulation CSV in Viser at real-time speed."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import numpy as np
import viser
from viser.transforms import SO3

from src.simulation_log import DEFAULT_LOG, GOAL_COLUMNS, PAYLOAD_COLUMNS, STATE_COLUMNS, columns, read_log


class SimulationViewer:
    """Display a completed log, including its initial and final samples."""

    def __init__(self, data, port=8080):
        self.data = data
        self.times = data["time_s"]
        self.start_time = float(self.times[0])
        self.end_time = float(self.times[-1])
        self.states = columns(data, STATE_COLUMNS)
        self.payloads = columns(data, PAYLOAD_COLUMNS)
        self.goals = columns(data, GOAL_COLUMNS)
        self.playhead = self.start_time
        self.playing = False
        # GUI callbacks run on other threads; playback changes happen in advance().
        self.actions = SimpleQueue()
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="Stork · simulation replay")
        self.server.scene.set_up_direction("+z")
        self.server.gui.configure_theme(dark_mode=True, show_share_button=False)
        self._build_scene()
        self._build_controls()
        self.server.on_client_connect(self._connect)
        self.update_scene()

    def _build_scene(self):
        scene = self.server.scene
        scene.add_grid("/ground", width=30, height=30, plane="xy")
        scene.add_frame("/origin", axes_length=1.5, axes_radius=.025)
        self.drone = scene.add_frame("/drone", show_axes=False)
        scene.add_box("/drone/body", color=(245, 145, 45), dimensions=(.7, .5, .25))
        for i, yaw in enumerate((np.pi / 4, -np.pi / 4)):
            scene.add_box(f"/drone/arm_{i}", color=(200, 205, 215), dimensions=(2.2, .10, .10),
                          wxyz=SO3.from_rpy_radians(0.0, 0.0, yaw).wxyz)
        for i, (x, y) in enumerate(((-.78, -.78), (-.78, .78), (.78, -.78), (.78, .78))):
            scene.add_icosphere(f"/drone/rotor_{i}", color=(60, 105, 200), subdivisions=2,
                               scale=(.34, .34, .035), position=(x, y, .1))
        self.payload = scene.add_icosphere("/payload", radius=.35, color=(245, 190, 55))
        self.tether = scene.add_line_segments("/tether", np.zeros((1, 2, 3)), (230, 230, 230), thickness=.04)
        self.goal = scene.add_icosphere("/active_goal", radius=.18, color=(245, 105, 190))
        scene.add_label("/active_goal/label", "Active payload goal", position=(0, 0, .6))
        scene.add_icosphere("/start", radius=.15, color=(80, 230, 120), position=self.payloads[0, :3])
        scene.add_label("/start/label", "Payload start", position=(0, 0, -.6))
        path_points = self.payloads[:, :3]
        path_segments = np.stack((path_points[:-1], path_points[1:]), axis=1)
        self.path = scene.add_line_segments("/payload_path", path_segments,
                                           (150, 120, 225), thickness=2, thickness_units="screen")

    def _build_controls(self):
        gui = self.server.gui
        gui.add_markdown(f"**Simulation replay · {self.data['controller'][0]}**\n\n"
                         "Recorded simulation truth. **1×** plays one logged second per real second. "
                         "Purple shows the recorded payload trajectory; pink is its active goal.")
        self.play_button = gui.add_button("Play")
        restart = gui.add_button("Restart")
        self.speed = gui.add_slider("Playback speed", min=.1, max=4.0, step=.1, initial_value=1.0)
        self.timeline = gui.add_slider("Time [s]", min=self.start_time, max=self.end_time,
                                       step=.001, initial_value=self.start_time)
        show_path = gui.add_checkbox("Show recorded trajectory", initial_value=True)
        self.status = gui.add_markdown("")

        self.play_button.on_click(self.on_play)
        restart.on_click(self.on_restart)
        self.timeline.on_update(self.on_seek)
        show_path.on_update(self.on_path_visibility)

    def on_play(self, event):
        self.actions.put(("play", None))

    def on_restart(self, event):
        self.actions.put(("restart", None))

    def on_seek(self, event):
        # Updating the slider during playback also triggers this callback.
        if event.client is not None:
            self.actions.put(("seek", event.target.value))

    def on_path_visibility(self, event):
        self.path.visible = event.target.value

    def _connect(self, client):
        points = np.vstack((self.states[:, :3], self.payloads[:, :3], self.goals))
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) / 2
        distance = max(12.0, np.linalg.norm(maximum - minimum))
        client.camera.up_direction = (0, 0, 1)
        client.camera.position = center + distance * np.array([1.1, -1.5, .65])
        # Viser translates look_at when position changes; set the fixed target last.
        client.camera.look_at = center

    def advance(self, elapsed):
        """Advance logged time from wall-clock elapsed time, with no physics solves."""
        while not self.actions.empty():
            action, value = self.actions.get_nowait()
            # A click or seek starts from its chosen time, not the previous frame's elapsed time.
            elapsed = 0
            if action == "play":
                if self.playhead >= self.end_time:
                    self.playhead = self.start_time
                self.playing = not self.playing
            elif action == "restart":
                self.playhead = self.start_time
            elif action == "seek":
                self.playhead = value
        if self.playing:
            self.playhead += elapsed * self.speed.value
        # The slider's text box can send values outside its range while typing.
        self.playhead = np.clip(self.playhead, self.start_time, self.end_time)
        if self.playhead >= self.end_time:
            self.playing = False
        self.play_button.label = "Pause" if self.playing else "Play"

    def update_scene(self):
        index = np.searchsorted(self.times, self.playhead, side="right") - 1
        state = self.states[index]
        drone_position = state[:3]
        payload_position = self.payloads[index, :3]
        payload_velocity = self.payloads[index, 3:]
        goal = self.goals[index]
        payload_speed = np.linalg.norm(payload_velocity)
        goal_error = np.linalg.norm(payload_position - goal)
        swing_degrees = np.degrees(state[12:14])
        with self.server.atomic():
            self.drone.position = drone_position
            self.drone.wxyz = SO3.from_rpy_radians(*state[6:9]).wxyz
            self.payload.position = payload_position
            self.tether.points = np.array([[drone_position, payload_position]])
            self.goal.position = goal
            self.timeline.value = self.playhead
            self.status.content = (
                f"**Time:** {self.playhead:.2f} / {self.end_time:.2f} s  \n"
                f"**Waypoint:** {int(self.data['waypoint_index'][index])}  \n"
                f"**Payload XYZ [m]:** {payload_position[0]:.2f}, {payload_position[1]:.2f}, {payload_position[2]:.2f}  \n"
                f"**Payload speed:** {payload_speed:.3f} m/s  \n"
                f"**Goal error:** {goal_error:.3f} m  \n"
                f"**Swing [deg]:** {swing_degrees[0]:+.2f}, {swing_degrees[1]:+.2f}"
            )

    def run(self):
        previous = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                self.advance(now - previous)
                previous = now
                self.update_scene()
                time.sleep(1 / 30)
        except KeyboardInterrupt:
            pass
        finally:
            self.server.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    data = read_log(args.csv)
    viewer = SimulationViewer(data, port=args.port)
    viewer.run()


if __name__ == "__main__":
    main()
