"""Plot simulation truth and applied commands from a completed CSV log."""

import argparse
from pathlib import Path

import numpy as np

from src.simulation_log import (
    ACCELERATION_COLUMNS, DEFAULT_LOG, GOAL_COLUMNS, PAYLOAD_COLUMNS, STATE_COLUMNS,
    columns, read_log,
)


def plot_log(data):
    """All panels use the same logged timestamps; no resampling is performed."""
    import matplotlib.pyplot as plt

    t = data["time_s"]
    states = columns(data, STATE_COLUMNS)
    payload = columns(data, PAYLOAD_COLUMNS)
    goals = columns(data, GOAL_COLUMNS)
    commands = columns(data, ACCELERATION_COLUMNS)
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True, layout="constrained")
    fig.suptitle(f"Simulation truth · {data['controller'][0]} · {t[-1] - t[0]:g} s")
    colors = ("tab:red", "tab:green", "tab:blue")

    for i, (name, color) in enumerate(zip("XYZ", colors)):
        axes[0, 0].plot(t, payload[:, i], color=color, label=f"{name} truth")
        axes[0, 0].step(t, goals[:, i], where="post", color=color, ls="--", alpha=.65, label=f"{name} goal")
        axes[1, 0].plot(t, states[:, i], color=color, label=name)
        axes[1, 1].plot(t, states[:, i + 3], color=color, label=name)
        axes[2, 0].plot(t, np.degrees(states[:, i + 6]), color=color, label=("Roll", "Pitch", "Yaw")[i])
        # Logged commands apply over the preceding interval, so use a pre-step.
        axes[3, 0].step(t[1:], commands[1:, i], where="pre", color=color, label=name)
    speed = np.linalg.norm(payload[:, 3:6], axis=1)
    axes[0, 1].plot(t, speed, color="black", label="Payload 3D speed")
    enforced = bool(np.all(data["payload_speed_limit_enforced"]))
    label = "Hard speed limit" if enforced else "Configured limit (not enforced by this controller)"
    axes[0, 1].plot(t, data["payload_speed_limit_m_s"], color="tab:red", ls="--", label=label)
    for i, (name, color) in enumerate(zip("XY", colors)):
        axes[2, 1].plot(t, np.degrees(states[:, 12 + i]), color=color, label=name)
        axes[3, 1].plot(t, np.degrees(states[:, 14 + i]), color=color, label=name)

    titles = (("Payload position", "Payload speed"), ("Drone position", "Drone velocity"),
              ("Drone attitude", "Tether swing"), ("Applied acceleration command", "Tether angular velocity"))
    units = (("Position [m]", "Speed [m/s]"), ("Position [m]", "Velocity [m/s]"),
             ("Angle [deg]", "Angle [deg]"), ("Acceleration [m/s²]", "Angular velocity [deg/s]"))
    for row in range(4):
        for col in range(2):
            ax = axes[row, col]
            ax.set_title(titles[row][col], fontsize=11)
            ax.set_ylabel(units[row][col])
            ax.grid(True, alpha=.25)
            ax.legend(fontsize=8, ncol=2 if (row, col) == (0, 0) else 1)
            if len(t) > 1:
                ax.set_xlim(t[0], t[-1])
    for ax in axes[-1]:
        ax.set_xlabel("Simulation time [s]")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output", type=Path, help="PNG/PDF output; default is CSV path with .png suffix")
    parser.add_argument("--no-show", action="store_true", help="Save the figure without opening a window")
    args = parser.parse_args(argv)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = read_log(args.csv)
    fig = plot_log(data)
    output = args.output or args.csv.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    speed = np.linalg.norm(columns(data, PAYLOAD_COLUMNS[3:]), axis=1)
    print(f"Read {len(data):,} samples from {data['time_s'][0]:g} to {data['time_s'][-1]:g} s.")
    print(f"Payload speed range: {speed.min():.6g} to {speed.max():.6g} m/s. Saved {output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
