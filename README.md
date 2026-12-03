# stork
MPC simulation study for multicopter with tether-suspended load. Acronym TBD.

## Simulation, CSV logs, plots, and replay

Edit `params.py` to configure payload start/destination XY (`A`, `B`), fixed
world `PAYLOAD_HEIGHT`, controller, duration, simulation/control periods, MPC
horizon, speed/acceleration limits, and output CSV. Defaults move the payload
from **(0, 0, 3) m to (5, 0, 3) m**, starting at rest with a vertical 9.6 m tether.
The MPC has a **1 m/s hard payload-speed bound**. No point cloud is required.

```bash
uv run python simulation.py
uv run python plot_simout.py
uv run python visualize.py
```

- **`simulation.py`** runs as fast as the controller allows and saves
  `logs/simout.csv` when complete. It includes the initial state and every 5 ms
  physics sample through the final state: 4,001 samples for the default 20 s.
- **`plot_simout.py`** reads that CSV, saves `logs/simout.png`, and opens the figure.
  Use `--no-show` on a headless machine. Panels show payload position and speed,
  drone position/velocity/attitude, tether angles/rates, and acceleration commands.
- **`visualize.py`** reads that CSV and starts Viser, normally at
  `http://127.0.0.1:8080`. Press **Play** to replay recorded simulation truth at
  real-time speed. Pause, restart, seek, change playback speed, or hide the
  recorded trajectory. The final frame remains visible. Stop the server with
  Ctrl+C. Replay uses recorded timestamps and performs no controller solves.

Select a different controller or output file without editing the configuration:

```bash
uv run python simulation.py --controller pd --duration 20 --output logs/pd.csv
uv run python plot_simout.py logs/pd.csv --no-show
uv run python visualize.py logs/pd.csv --port 8081
```

The PD option clips acceleration commands but **does not enforce the payload
speed bound**. CSV metadata and the speed plot record this distinction.

### Callable runner and fixed-goal controller

`run()` constructs the fixed goal and controller internally, holds the goal
throughout the run, and returns a dictionary of NumPy arrays without writing
files. Optional arguments select the controller, duration, or a full initial
state. The simulation runs through the first physics sample at or after the
requested duration.

```python
from simulation import run
from src.simulation_log import save_result

result = run()  # Reads params.py; controller="pd" selects the baseline.
print(result["t"][-1], result["payload"][-1])
save_result(result, "logs/my_run.csv")
```

Every array has one row per physics sample, including time zero:

| Key | Shape | Meaning |
| --- | --- | --- |
| `t` | `(M,)` | Simulation time [s] |
| `x` | `(M, 16)` | Full drone/tether state |
| `u` | `(M, 3)` | World XYZ acceleration command [m/s²], excluding gravity |
| `actuation` | `(M, 4)` | Thrust [N] and body torques [Nm] |
| `payload` | `(M, 6)` | Payload XYZ [m] and velocity [m/s] |
| `goal` | `(M, 3)` | Fixed payload goal XYZ [m] |
| `solve`, `updated` | `(M,)` | Controller compute time [s] and update flag |
| `controller`, `speed_limit`, `speed_limit_enforced` | `(M,)` | Controller name, configured speed limit [m/s], and enforcement flag |

For an external control loop, use the smaller fixed-goal interface:

```python
import numpy as np
from src.mpc import MPC

x_B = np.zeros(16)
x_B[:3] = [5, 0, 12.6]  # Drone state for a stationary payload at [5, 0, 3].
controller = MPC(x_B)
a_cmd = controller.solve(measured_state)  # Full 16-state estimate -> acceleration (3,).
```

Construct the controller once and call `solve(x)` every `params.DT_MPC` seconds.
`controller.engine` exposes the existing nonlinear solver and its last prediction.
The adapter uses `PayloadStateMPC`, the original 16-state taut-tether plant,
0.1 s outer updates, 0.005 s integration, and 30 horizon intervals. It retains
the payload costs in `payload_mpc_settings()` and zero command-change penalty.
`MaxPayloadVelocity` checks 3D speed including swing at every integration sample,
including the initial state. Acceleration-component and coordinate-singularity
bounds also apply. Failed solves raise `MPCSolveError`.

The standalone runner accepts no point cloud, `use_h_ref`, distance, or normal
arguments: it has no terrain following or avoidance. `PAYLOAD_HEIGHT` is a world
Z coordinate, not AGL. Both endpoint goals are stationary with zero attitude,
velocity, and swing; the drone goal is one tether length above the payload.
`run(start_state=x)` preserves the supplied moving/swinging state while B stays
at its configured height. Height and arrival remain soft tracking objectives.
For interactive XY retargeting at captured payload height, the earlier
`PayloadWaypointMPC` / `HoverSimulation` workflow below is unchanged.

The CSV schema in `src/simulation_log.py` is unchanged, so existing plots and
replays remain usable. It records all state, payload, goal, input, timing, and
speed-limit fields above; the legacy `waypoint_index` is 1 for fixed B. State
fields are simulation truth, not estimates. Inputs on a row at time `t` were
applied over the preceding physics interval; the initial row has zero inputs.
Controller compute time is zero on rows without an update. Plots use recorded
timestamps and limits, with solid truth traces and dashed reference/limit traces.
Re-running with the same output path replaces that CSV; choose `--output` to
keep separate runs. Generated `logs/` files are ignored by Git.

`simple_mpc.py` forwards to `simulation.py` for command-line compatibility.
The former `Simulation` class and controller factory have been replaced by
`run()` and `MPC(x_B).solve(x)`; Python callers should use those interfaces.

## Note to friends

When programming in python, my preferred package manager is `uv`. It's the best. Just clone the project then run `uv sync` in the root directory. If you haven't installed `uv`, follow the instructions here: [uv installation](https://docs.astral.sh/uv/getting-started/installation/).

## Running `uv` projects

Instead of doing python this python that, run python programs by doing: `uv run <program_name>.py` e.g.
```
uv run main.py
```

## Adding packages

run `uv add <package_name>` e.g.
```
uv add scipy
```

## Downloading data

I added the point cloud data to a hugging face repository since it's too large to add here ~500 MB. Get the data by running:

```
uv run download_data.py
```

## Excavation mission setup and hover simulation

Run the simulation in Viser's browser viewer:

```bash
uv run python main.py --lidar-radius 20
```

Open the printed local URL (normally `http://127.0.0.1:8080`). Use `--port` to
choose another port. This loads `data/excavation/excavation.ply` and displays the
point cloud, a drone, the 9.6 m tether, and its payload. Drag to orbit and scroll
to zoom. The green ring is the hover target. On-screen positions are simulated
truth in metres. The drone now spawns away from the map centre, above a suggested
start on the raised area at local XY `(16, -12)`. The suggested destination is
inside the lower excavation at `(4, 12)`, about 27 m away.

### Choose start and destination

In **Start and destination**, use **Pick start on terrain** or **Pick destination
on terrain**, then click the cloud. **Top-down map** helps with selection;
**Cancel picking** returns to normal navigation. You can also enter XY directly.
The green marker is the start, pink is the destination, and small spheres show
their surface references. The vertical lines show the ground-to-drone offsets.

**Payload ground offset [m]** defaults to 3 m. At each endpoint independently:

```text
payload_z = local_surface_z + offset
drone_z   = local_surface_z + offset + 9.6 m tether
```

The surface reference is the **highest sampled point within 1 m horizontally**
of the selected XY. This uses the simulator's full sampled scene for human
mission setup, separately from the robot's sensed knowledge. It is a placement
heuristic, not ground segmentation; it can select an object's top. Locations
without nearby samples are rejected. The UI displays the resulting heights.

Editing these controls updates the endpoint preview. **Spawn at start / reset
knowledge** applies the selected start and offset, zeros the drone's velocities,
and resets simulation time and accumulated scans. The drone then holds there.
Changing the destination edits the preview only. With `--controller mpc`, use
**Execute / retarget payload XY** to command the payload from its current moving
state. The transfer holds the payload's height captured when Execute is pressed;
the destination ground-offset preview does not select its flight height.

The dashed line is only an endpoint connector, not the MPC prediction. The
suggested pair crosses raised terrain;
endpoint clearance alone does not maintain clearance along that connector.
Payload waypoint execution does not perform obstacle avoidance or terrain following.

For repeatable selections, copy the command in **Reproduce these endpoints**:

```bash
uv run python main.py --start-xy 16 -12 --goal-xy 4 12 --clearance 3
```

XY coordinates are local, not original PLY coordinates. The defaults are chosen
for the excavation dataset; set appropriate XY values when using another cloud.
The same CLI start works in headless mode and Open3D; interactive endpoint
selection and destination annotations are currently specific to Viser.

### Simulated perception

- **Cyan points:** the robot's accumulated knowledge, retained after leaving range.
- **Gray points:** unseen world points, shown only as a reference for the viewer.
- **Gold wire sphere:** the scanner's radius, centred on the drone.

The ideal range sensor takes an initial scan at t=0, then scans every **0.1 s
(10 Hz of simulation time)**. Each scan finds all scene points whose 3D Euclidean
distance to the drone is at most the radius. A SciPy KD-tree indexes the scene;
the viewer updates cloud buffers only when the known set changes.

Change **LiDAR radius [m]** or **Manual hover target [m]** in the sidebar to explore.
Radius changes take effect on the next scan; reducing it does not erase past
knowledge. Uncheck **Show unseen world points** to view only the robot's map.
**Pause** freezes dynamics and scanning. **Spawn at start / reset knowledge** returns
to the selected start and clears the map before taking a new initial scan.
**Nudge drone**, **Focus drone**, and **View whole site** are also available.

`simulation.known_points` is an `(N, 3)` NumPy array in the local world frame for
an outer-loop/MPC controller to consume. The full scene stays on the simulation
side in `RangeLidar`; unseen points are not included in this array. The current
naive hover controller does not use these points for avoidance.

The simulation uses `src/nonlinear_model.py` and the existing
`ArduPilotFlightController`, with an outer position/velocity PD loop by default.
Use `--controller mpc` for the nonlinear CasADi controller described below. The plant
uses fixed 5 ms forward Euler steps, holding each thrust/torque command for one step. The drone
starts at equilibrium; **Nudge drone** applies a small velocity disturbance to
demonstrate recovery. This is a hover prototype with a taut, fixed-length tether;
collision response and sensor occlusion are not implemented. This
range-only model sees points **through walls** inside the ball; it does not model
beam directions, occlusion, measurement noise, or an actual LiDAR scan pattern.

The PLY's `x`, `y`, and `z` fields supply geometry. Viser colours indicate
knowledge; intensity is unused. We **assume metres and +Z up**, since the PLY
does not declare units or a coordinate system. The local origin uses the full
cloud's horizontal bounding-box centre and the highest point within a 3 m
horizontal radius as its vertical reference. This is a placement heuristic,
not ground segmentation. This defines the coordinate origin only. The selected
start and destination use their own local surface heights as described above.
The original file is unchanged, and its origin offset is printed at startup.

The viewer and sensor both use a uniformly subsampled scene, with at most
500,000 points by default. The local origin still uses the full source cloud.
Change the scene limit or payload clearance with:

```bash
uv run python main.py --max-points 1000000 --clearance 5
```

Viser meshes, line segments, coordinate frames, and labels provide space for
future paths, constraints, and annotations in `src/viser_viewer.py`. Physics and
perception remain independent of either viewer.

The original Open3D viewer is still available, with height colours and the drone
trajectory (knowledge colouring is currently specific to Viser):

```bash
uv run python main.py --viewer open3d
```

Open3D requires a desktop session with graphics support. On Linux Wayland
desktops it uses XWayland when `DISPLAY` is available.

For numerical verification without a window:

```bash
uv run python main.py --headless --duration 30 --nudge
uv run python -m unittest discover -s tests -v
```

Headless output includes known-point counts and scan timing. `--duration` also
stops either viewer after that many simulated seconds. Without it, stop Viser
with Ctrl+C in the terminal; closing the browser alone does not stop the server.

## Nonlinear acceleration MPC

CasADi is a project dependency (`uv sync` installs it). Run the existing simulation
with the payload MPC outer loop:

```bash
uv run python main.py --controller mpc --headless --duration 3 --nudge
uv run python main.py --controller mpc --mpc-horizon 40 --mpc-period 0.1 \
  --max-velocity 3 --max-acceleration 2 2 3
```

Without `--execute`, the simulation holds at the start and waits for a command.
To move the **payload** to the supplied XY at approximately 1 m/s, including a
settling period after this roughly 27 m transfer:

```bash
uv run python main.py --controller mpc --execute --payload-speed 1 \
  --start-xy 16 -12 --goal-xy 4 12 --headless --duration 45
```

Omit `--headless` to view execution in Viser. Start and destination here are local
world XY coordinates. `--clearance` places the initial payload above the start;
**each XY command captures the current payload Z and holds that fixed world
height**. Destination ground height is preview information only. There is no
terrain following, obstacle avoidance, wind model, or backup-trajectory planning
in this execution mode. The controller receives the measured state and supplied
goal; it does not read the full scene or LiDAR points.

In Viser, select/edit **Destination XY**, set **Desired payload speed**, then
press **Execute / retarget payload XY**. Editing the destination alone leaves the
active goal unchanged. Pressing Execute again immediately replans from current
position, velocity, attitude, and swing, without respawning, zeroing velocity,
resetting time, or clearing scans. **Brake / hold payload here** commands the
current payload XY at its current height; the moving system still takes time to
brake and settle. Editing **Manual hover target** leaves transfer mode. Only
**Spawn at start / reset knowledge** respawns the system.

The active payload goal is a pink ring at the captured height. The purple line
shows the current predicted payload motion, separate from the dashed endpoint
preview. Feedback reports payload XYZ, XY and height errors, XY/vertical speed,
swing, and last solve time. "Arrived and settled" means measured 3D payload error
below 0.1 m, payload and drone speeds below 0.05 m/s, and swing angle/rate vector
norms below 0.02 rad and 0.02 rad/s. These are feedback criteria, not swing
constraints or terminal safety guarantees.

`src/payload_mpc.py` provides `PayloadWaypointMPC`. Its objective tracks symbolic
**payload position and velocity**, with soft swing/attitude and input penalties.
Every solve starts from the full measured 16-state estimate. A local reference
is rebuilt from current payload position and velocity toward the XY goal; its
desired XY speed tapers within a 1.5-second approach distance, with reference
acceleration limited to 0.5 m/s². The nonlinear MPC optimizes the drone
acceleration sequence needed to follow that payload motion. This is local
receding-horizon motion planning/control, with no precomputed global route.

`--payload-speed` is a desired cruise speed, **not a hard payload speed bound**.
An initially faster payload can slow down smoothly rather than making the NLP
infeasible. It may exceed the desired speed transiently. `--max-velocity` remains
a separate hard drone speed limit, and `--max-acceleration` limits the commanded
acceleration components. No additional swing-angle cap was added. The existing
coordinate-singularity safeguards remain. Initial states violating hard bounds
can still be infeasible.

The payload controller defaults to 40 × 0.1 s = 4 s of prediction, to look ahead
through acceleration and braking of the long tether. Both timing values remain
configurable. Solve times depend on horizon and state; execution is synchronous
and is **not guaranteed to meet a 0.1 s wall-clock deadline**. Headless output
reports payload errors/speed/swing, maximum height error, initial hover solve
time (including solver setup), and median/maximum subsequent solve times.

For direct use without any scene or mission-selection code:

```python
from src.hover_simulation import HoverSimulation
from src.payload_mpc import PayloadWaypointMPC

mpc = PayloadWaypointMPC(cruise_speed=1.0)
simulation = HoverSimulation([0, 0, 12.6], outer_loop=mpc)
simulation.set_payload_goal([8, 0])  # Captures payload Z=3 m; does not reset state.
for _ in range(3600):
    simulation.step()

# Can be called during motion; captures the payload's current Z again.
simulation.set_payload_goal([2, 4])
print(simulation.payload_goal, simulation.payload_velocity)
```

In an external control loop, call `mpc.set_payload_goal(measured_state, goal_xy)`
on each new command, then `mpc.compute_acceleration(measured_state, hover_target)`
every `mpc.period`. The legacy hover target argument is used only when no payload
goal is active. Use `payload_mpc_settings(...)` to override payload tuning. For
this subclass's low-level `solve`, the first six reference entries represent
payload position/velocity; the estimated and predicted state remains the full
drone/tether state. `NonlinearMPC` retains its original drone-state tracking API,
and `--controller pd` retains the original PD hover baseline.

`src/outer_loop_controller.py` defines the `AccelerationController` interface:
`compute_acceleration(state, target)` returns `[ax, ay, az]` in world coordinates,
in m/s², **excluding gravity** (+Z up; zero means hover). A controller also exposes
its update `period` and `reset()`. `HoverSimulation` holds that acceleration until
the next outer-loop update, while its existing attitude/rate controller continues
to run every 5 ms. The original PD controller implements the same interface.

`src/mpc_model.py` predicts the full 16-state system:

```text
[x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r,
 alpha_x, alpha_y, alpha_x_dot, alpha_y_dot]
```

It shares the plant and inner-loop equations with the numerical simulation,
including the nonlinear tether dynamics and attitude/rate response. Its default
0.1 s command interval contains twenty 5 ms Euler steps, each recalculating the
inner-loop thrust and torque. This matches the simulator's integration scheme;
keep the prediction and simulation inner-loop settings and physics steps equal.
Yaw is held at zero, consistent with the current inner loop's small-angle mapping.

`src/mpc_controller.py` uses [CasADi Opti](https://web.casadi.org/docs/#opti-stack)
with IPOPT and multiple shooting. The legacy `NonlinearMPC` defaults are 25 intervals (2.5 s), full-state
tracking penalties (including payload swing), acceleration effort, command-change
penalties, and a terminal state cost. `MPCSettings` exposes timing, weights, and
solver tolerances. The next solve starts from the shifted previous input sequence,
rolled out from the new measured state. These are starting settings for simulation,
not a tuned flight controller or a real-time execution guarantee.

### Existing low-level constraint API

Constraints are composed when building a controller. The optional obstacle API
below remains available separately; payload waypoint execution does not enable
or feed points to it:

```python
import numpy as np

from src.hover_simulation import HoverSimulation
from src.mpc_constraints import MaxAcceleration, MaxVelocity, PayloadClearance, StateConstraint
from src.mpc_controller import MPCSettings, NonlinearMPC

# A small example obstacle set in the local world frame.
obstacles = np.array([[2.0, 0.0, 3.0], [2.0, 1.0, 3.0]])
clearance = PayloadClearance(obstacles, minimum_distance=0.8)
mpc = NonlinearMPC(
    settings=MPCSettings(horizon=25, period=0.1),
    constraints=[
        MaxVelocity(2.0),                       # Euclidean drone speed [m/s]
        MaxAcceleration((2.0, 2.0, 3.0)),        # Per-axis command magnitudes [m/s²]
        StateConstraint(lambda x: x[2], 10, 20), # Drone altitude [m]
        clearance,
    ],
)
simulation = HoverSimulation([0, 0, 12.6], outer_loop=mpc)
simulation.target[:] = [0.5, 0, 12.6]
for _ in range(600):
    simulation.step()

prediction = mpc.last_solution
print(prediction.acceleration)       # First acceleration command, shape (3,)
print(prediction.states.shape)       # (N+1, 16), time-major
print(prediction.accelerations.shape) # (N, 3)
print(prediction.status, prediction.solve_time)
```

With `constraints=None`, the defaults are `MaxVelocity(3)` and
`MaxAcceleration((2, 2, 3))`. An explicit list replaces those defaults. Pitch and
the second tether angle are always restricted to ±1.2 radians at shooting nodes
to stay away from the model's coordinate singularities. Keep commands within
the existing inner loop's modest-acceleration regime; a free-fall command
`[0, 0, -g]` makes its thrust-to-attitude conversion undefined.

`PayloadClearance` enforces squared distance to **every supplied point**, which
is equivalent to requiring the nearest supplied point to be at least the given
distance away. No fixed nearest-neighbour assignment or linearization is used.
The distance is measured from the payload centre: include its radius in the
requested margin. Use `clearance.set_points(new_points)` between solves to update
point positions with the same `(M, 3)` shape; construct a new controller when the
point count changes. An empty `(0, 3)` set adds no clearance constraints.

The number of clearance inequalities grows with point count × horizon. For real
map use, supply a manageable obstacle set derived from `simulation.known_points`;
selection/downsampling is the caller's responsibility, and omitted or unseen
points are not covered. These clearance constraints apply at initial, intermediate shooting,
and terminal nodes, **not at every integration substep or continuously between
nodes**. They do not check the drone body, tether, surfaces between cloud samples,
or account for prediction/measurement error. This is local nonlinear optimization,
not a global collision-free route planner.

`StateConstraint` accepts a CasADi-compatible scalar/vector expression of the
state and lower/upper bounds. For more general constraints (input rates, distance
fields, time-varying bounds, etc.), implement `MPCConstraint.apply(opti, states,
accelerations, model)`. The arrays passed to this hook have **time in columns**;
`model.payload_position(state)` provides symbolic payload geometry. Hooks may
create Opti parameters and update them with `opti.set_value()` between solves.

For direct use, `mpc.solve(state, reference, previous_acceleration=...)` returns an
`MPCSolution` with the trajectory, objective, status, iteration count, and solve
time. References may be a drone position `(3,)`, a full-state setpoint `(16,)`, or
a time-major state trajectory `(N+1, 16)`. Position references set other reference
states to zero. The previous acceleration defaults to the last returned command;
pass the actually applied command if it differs. `reset()` clears this history.
Infeasible/failed solves raise `MPCSolveError` and do not return a command; the
simulator propagates the error. Hard initial-state constraints can be infeasible
if the measured state already violates a limit.

Run the model, constraint, solver, and closed-loop checks with:

```bash
uv run python -m unittest discover -s tests -v
```
