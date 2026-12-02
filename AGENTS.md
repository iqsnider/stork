# Stork agent guide

## Project and working preferences

Stork is a Python simulation study of a multicopter with a tether-suspended
payload. Use the Python/`uv` workflow below for this repository.

- Prefer small, explicit implementations. The user asked for a naive
  start-to-goal experiment with a payload-speed constraint and swappable controllers.
- Keep experiment configuration at the top of `simulation.py` for now.
- Preserve unrelated user changes. The working tree already contained substantial
  uncommitted MPC and excavation-viewer work; do not reset or overwrite it.
- Use `uv` for dependencies and execution. Keep `pyproject.toml` and `uv.lock`
  consistent when adding dependencies.
- Keep physics/control, CSV logging, plotting, and replay separate.
- For plotting work, also read `../plotting.md` when available. Label units,
  distinguish simulation truth from references, and use red/green/blue for XYZ.

## What has been implemented

1. A CasADi/IPOPT nonlinear MPC using the same drone, inner-loop, and tether
   equations as the numerical plant.
2. A simpler fixed-goal payload experiment, with a hard bound on payload speed
   including motion caused by tether swing. It does not generate a moving cruise
   reference.
3. A standalone runner with swappable controllers, completed-run CSV logging,
   a separate Matplotlib plotter, and a separate Viser CSV replay app.

The standalone workflow is the current entry point. The earlier excavation
workflow remains available separately.

## Run commands

Run from the repository root:

```bash
uv sync
uv run python simulation.py
uv run python plot_simout.py
uv run python visualize.py
```

The simulation writes `logs/simout.csv` when complete. The plotter saves
`logs/simout.png` and opens a figure. Use `--no-show` for headless plotting.
Viser normally serves `http://127.0.0.1:8080`; press **Play** in the browser,
and stop the server with Ctrl+C.

```bash
uv run python simulation.py --controller pd --duration 20 --output logs/pd.csv
uv run python plot_simout.py logs/pd.csv --no-show
uv run python visualize.py logs/pd.csv --port 8081
```

`visualize.py` replays a completed CSV at real-time speed. It supports pause,
restart, seek, playback speed, and trajectory visibility. It does not run the
controller live. The numerical simulation runs as fast as computation allows;
MPC solves are synchronous and are not guaranteed to meet a wall-clock deadline.

## Code map

| File | Responsibility |
| --- | --- |
| `simulation.py` | Top-level settings, controller factory, plant stepping, waypoint progression, completed-run CSV save |
| `plot_simout.py` | Read CSV and plot payload/drone motion, attitude, swing, and acceleration commands |
| `visualize.py` | Read CSV and replay drone, tether, payload, goal, and trajectory in Viser |
| `src/simulation_log.py` | Shared CSV column names, units, row construction, writing, and reading |
| `src/mpc_controller.py` | General nonlinear MPC, objective, solver configuration, and initialization from the previous solution |
| `src/mpc_model.py` | Symbolic prediction including inner-loop response and integration samples |
| `src/mpc_constraints.py` | Payload/drone speed, acceleration, custom state, and optional payload-clearance constraints |
| `src/payload_mpc.py` | Payload tracking costs; `PayloadStateMPC` and the earlier `PayloadWaypointMPC` |
| `src/outer_loop_controller.py` | PD controllers and the earlier position-target controller interface |
| `src/inner_loop_controller.py` | Acceleration/yaw command to thrust and torque |
| `src/nonlinear_model.py` | Shared numerical/symbolic dynamics and payload kinematics |
| `src/config.py` | Physical parameters, including the 9.6 m tether |
| `simple_mpc.py` | Compatibility entry point forwarding to `simulation.py` |
| `main.py`, `src/hover_simulation.py`, `src/viser_viewer.py` | Earlier excavation/perception/live-viewer workflow |

The standalone workflow needs no point-cloud download. The older excavation
workflow uses `data/excavation/excavation.ply`; see `README.md` for its setup.

## State, control, and waypoint conventions

The full plant state has 16 entries:

```text
[drone_x, drone_y, drone_z,
 drone_vx, drone_vy, drone_vz,
 roll, pitch, yaw,
 body_p, body_q, body_r,
 swing_x, swing_y, swing_rate_x, swing_rate_y]
```

Positions use metres, velocities m/s, angles radians, and angular rates rad/s.
The world frame is +Z up. The tether is fixed length and assumed taut.
Payload position/velocity are derived from drone state and tether geometry.

For the standalone runner, a controller provides:

```python
period: float
reset()
compute_acceleration(state, goal_state)  # returns shape (3,)
```

Both input states are full 16-vectors. The output is world-frame commanded
acceleration **excluding gravity**; zero means hover. The runner holds it until
the next controller update while the inner loop runs every physics step.
Add controllers in `make_controller()`, or pass an instance to
`Simulation(controller=...)`. Controller periods must be integer multiples of
the physics step. Prediction and plant integration steps must match.

`PayloadStateMPC` converts the full goal state to the payload-output reference
expected by the low-level MPC solver. `StatePDController` accepts a full goal
state too. The older `PositionHoldController` accepts a position target, and
`PayloadWaypointMPC.compute_acceleration()` has the older hover/XY-command API;
do not interchange these target conventions.

`WAYPOINTS` contains payload XYZ positions. The first initializes the default
hover; subsequent points are stationary goals with zero attitude, velocity, and
swing. The drone goal is one tether length above the payload. Edit `START_STATE`
for a moving or swinging initial condition. The runner advances at a control
update after the current waypoint has settled, then holds the last goal until
the configured duration expires.

## Current standalone defaults and MPC behavior

- Payload waypoints: `(0, 0, 3)` to `(5, 0, 3)` m.
- Duration: 20 s; physics/inner-loop step: 0.005 s.
- Outer-loop period: 0.1 s; MPC horizon: 30 intervals, or 3 s.
- Payload speed: hard Euclidean 3D bound of 1 m/s for MPC.
- Acceleration command limits: ±(2, 2, 3) m/s².
- Coordinate guards: drone pitch and second tether angle within ±1.2 rad.
- Waypoint tolerances: payload position error < 0.05 m; drone and payload speeds
  < 0.05 m/s; swing angle/rate vector norms < 0.02 rad and 0.02 rad/s.

The cost tracks a fixed payload position/velocity goal, penalizes attitude,
angular rates, swing, and acceleration effort, and adds a terminal tracking cost.
Weights live in `payload_mpc_settings()`. The standalone runner overrides the
horizon to 30 and disables the command-change penalty. Its settings differ from
the earlier excavation command's defaults.

`MaxPayloadVelocity` checks shooting nodes and every prediction integration
sample, normally every 5 ms. Checking only 0.1 s nodes previously allowed small
speed overshoots between them; preserve the integration-sample checks. This is
a discrete-time constraint, not a continuous-time guarantee. The initial state
must satisfy hard bounds. Failed solves raise `MPCSolveError`; there is no
fallback controller.

The PD baseline clips acceleration commands but does **not** enforce payload
speed. CSV metadata and speed-plot labeling distinguish this explicitly.

Height and arrival are soft tracking objectives, not hard terminal equalities.
The standalone experiment has no obstacle avoidance, terrain following, wind
model, terminal safety constraint, or backup trajectory. `PayloadClearance`
exists as an optional low-level constraint but is not enabled or fed LiDAR points
by this runner. It checks payload distance to supplied points at shooting nodes,
not the drone, cable, or all integration samples.

## Logging and plotting contract

- The CLI saves CSV only after the full run completes, including initial and
  final samples. Default timing gives 4,001 samples for 20 s.
- Rows include all 16 states, derived payload position/velocity, active payload
  goal, waypoint index, acceleration commands, thrust/torques, controller update
  flags, controller compute time, speed-limit metadata, and controller name.
- State and payload fields are simulation truth, not estimates or sensor data.
- Inputs on the row at time `t` were applied over the preceding physics interval.
  Initial input fields are zero because no command has yet been applied.
- Controller compute time is wall-clock time and is zero on non-update rows.
- Plot and replay code consume the CSV schema; they must not substitute current
  experiment settings for the settings/goals recorded in an older log.
- Keep readers/writers/plots consistent when changing column names or units.
- Reusing an output path replaces the file. Use separate `--output` paths to
  retain experiments. `logs/` is ignored by Git; generated logs/plots are not source.

## Verification

Use checks relevant to the change:

```bash
uv run python -m unittest discover -s tests -p test_simulation_io.py -v
uv run python -m unittest discover -s tests -p test_mpc.py -v
uv run python -m unittest discover -s tests -p test_simple_mpc.py -v
uv run python -m unittest discover -s tests -v
git diff --check
```

The full transfer/MPC tests can take several minutes. `test_simulation_io.py`
covers CSV round-tripping, command timing, controller substitution, waypoint
advancement, malformed logs, plot labeling, and replay timing. `test_simple_mpc.py`
retains the complete fixed-goal transfer and payload-speed checks despite its
older filename. `test_mpc.py` checks prediction against the numerical plant,
constraints, solver behavior, and closed-loop tracking.

Last verified during the architecture refactor on 2026-12-02:

- Default MPC run completed, saved 4,001 samples, reached and settled at the goal,
  and respected the 1 m/s payload-speed bound at every physics sample.
- All seven simulation-I/O/replay tests passed; the generated state plot was inspected.
- Viser startup, HTTP serving, scene updates, seek, and playback logic were checked.
  Browser rendering was not inspected because the browser access host was unavailable.

These are historical results; rerun relevant checks after implementation changes.
