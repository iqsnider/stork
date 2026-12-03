# Stork agent guide

## Project and working preferences

Stork is a Python simulation study of a multicopter with a tether-suspended
payload. Use the Python/`uv` workflow below for this repository.

- Prefer small, explicit implementations. The standalone A-to-B experiment uses
  params, a fixed-goal controller, and a callable runner returning NumPy arrays.
- Keep standalone experiment configuration in `params.py`.
- Preserve unrelated user changes; do not reset or overwrite them.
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
3. A standalone callable runner with MPC/PD selection, completed-run CSV logging,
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
| `params.py` | A/B payload XY, fixed world height, timing, horizon, controller choice, limits, CSV path |
| `simulation.py` | `run()` constructs the goal/controller, steps the plant, and returns arrays; CLI saves CSV |
| `src/mpc.py` | `MPC(x_B).solve(x)` fixed-goal acceleration adapter around the existing nonlinear engine |
| `plot_simout.py` | Read CSV and plot payload/drone motion, attitude, swing, and acceleration commands |
| `visualize.py` | Read CSV and replay drone, tether, payload, goal, and trajectory in Viser |
| `src/simulation_log.py` | Shared CSV schema, `save_result(result, path)`, row writing, and reading |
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

## State, control, and goal conventions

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

For the standalone controller:

```python
from src.mpc import MPC
controller = MPC(x_B)  # Fixed full 16-state goal.
a_cmd = controller.solve(x)  # Current full state -> acceleration (3,).
```

The output is world-frame commanded acceleration **excluding gravity**; zero
means hover. The runner holds it for `params.DT_MPC` while the inner loop runs
every `params.DT_SIM`. These periods must have an integer ratio. Prediction and
plant integration steps must match. The adapter's `engine` is the existing
`PayloadStateMPC`; preserve its objective, solver, constraints, and full nonlinear
16-state prediction. Do not substitute trunk's different controller or plant.

`simulation.run(*, controller=None, duration=None, start_state=None)` reads
`params.py`, constructs the full goal state at B, and returns time-major arrays.
Defaults start at A with zero velocity/attitude/swing. Both endpoints use
`PAYLOAD_HEIGHT` as world Z; the drone is one tether length above the payload.
A supplied `start_state` preserves every component; the goal remains fixed at
its configured height. There is no standalone multi-waypoint progression.
`Simulation` and `make_controller` have been removed; do not restore generic
controller lifecycle/factory machinery for this simple runner.

Results include `t`, `x`, `u` (acceleration), `actuation` (thrust/torques), `payload`
(XYZ/velocity), `goal` (payload XYZ), `solve`, `updated`, `controller`,
`speed_limit`, and `speed_limit_enforced`. Every value is an array with the same
sample count, including initial/final samples. `run()` has no file side effects;
`save_result` converts the arrays to the unchanged CSV schema.

`PayloadStateMPC` converts the full goal to the payload-output reference expected
by the low-level solver. `StatePDController` accepts a full goal too. The older
`PositionHoldController` accepts a drone position, and `PayloadWaypointMPC` has
the separate hover/captured-height XY interface. Preserve that earlier mode and
its retargeting behavior in `main.py` / `HoverSimulation`.

No point-cloud, `use_h_ref`, distance, or normal arguments exist in the standalone
API. Do not add unused terrain parameters or dummy metrics to mimic trunk.

## Current standalone defaults and MPC behavior

- Payload start and goal: `(0, 0, 3)` to `(5, 0, 3)` m.
- Duration: 20 s; physics/inner-loop step: 0.005 s.
- Outer-loop period: 0.1 s; MPC horizon: 30 intervals, or 3 s.
- Payload speed: hard Euclidean 3D bound of 1 m/s for MPC.
- Acceleration command limits: ±(2, 2, 3) m/s².
- Coordinate guards: drone pitch and second tether angle within ±1.2 rad.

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
  goal, legacy waypoint index (1 for fixed B), acceleration, thrust/torques,
  controller update flags and compute time, speed-limit metadata, and controller name.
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
covers result arrays/CSV round-tripping, held-command timing, endpoint settings,
malformed logs, plot labeling, and replay timing/camera behavior.
`test_simple_mpc.py` retains the complete fixed-goal transfer and payload-speed
checks despite its older filename. `test_mpc.py` checks prediction against the
numerical plant, constraints, solver behavior, and tracking. `test_payload_mpc.py`
covers the earlier cruise-reference transfer and moving/swinging retargeting.
