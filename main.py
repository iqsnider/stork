"""Hover or execute payload XY transfers at fixed payload height in the excavation."""

import argparse
import json

import numpy as np

from src.excavation_scene import DEFAULT_CLOUD, load_excavation
from src.hover_simulation import HoverSimulation
from src.mission import DEFAULT_GOAL_XY, DEFAULT_START_XY, MissionEndpoints, TerrainSurface
from src.perception import RangeLidar


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", type=str, default=str(DEFAULT_CLOUD))
    parser.add_argument("--max-points", type=int, default=500_000, help="Maximum scene points for the viewer and sensor")
    parser.add_argument("--clearance", type=float, default=3.0, help="Payload-centre height above local surface [m]")
    parser.add_argument("--start-xy", type=float, nargs=2, default=DEFAULT_START_XY, metavar=("X", "Y"), help="Start in local map coordinates [m]")
    parser.add_argument("--goal-xy", type=float, nargs=2, default=DEFAULT_GOAL_XY, metavar=("X", "Y"), help="Destination in local map coordinates [m]")
    parser.add_argument("--headless", action="store_true", help="Run dynamics without opening a viewer")
    parser.add_argument("--duration", type=float, help="Simulation seconds; headless default is 30")
    parser.add_argument("--nudge", action="store_true", help="Start with a small drone velocity disturbance")
    parser.add_argument("--viewer", choices=("viser", "open3d"), default="viser")
    parser.add_argument("--lidar-radius", type=float, default=20.0, help="Spherical LiDAR range [m], updated at 10 Hz")
    parser.add_argument("--port", type=int, default=8080, help="Local Viser server port")
    parser.add_argument("--controller", choices=("pd", "mpc"), default="pd", help="Outer-loop acceleration controller")
    parser.add_argument("--mpc-horizon", type=int, default=40, help="MPC prediction intervals")
    parser.add_argument("--mpc-period", type=float, default=0.1, help="MPC command period [s], multiple of 0.005")
    parser.add_argument("--max-velocity", type=float, default=3.0, help="MPC drone speed limit [m/s]")
    parser.add_argument("--max-acceleration", type=float, nargs=3, default=(2.0, 2.0, 3.0),
                        metavar=("AX", "AY", "AZ"), help="MPC component acceleration limits [m/s²]")
    parser.add_argument("--execute", action="store_true", help="Execute payload transfer to --goal-xy using MPC")
    parser.add_argument("--payload-speed", type=float, default=1.0, help="Desired payload XY cruise speed [m/s], not a hard bound")
    args = parser.parse_args(argv)
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive and finite")
    if args.execute and args.controller != "mpc":
        parser.error("--execute requires --controller mpc")
    try:
        environment = load_excavation(args.cloud, args.max_points, args.clearance)
        terrain = TerrainSurface(environment.points)
        mission = MissionEndpoints(terrain.ground_at(args.start_xy), terrain.ground_at(args.goal_xy), args.clearance)
        environment.target = mission.start
        lidar = RangeLidar(environment.points, args.lidar_radius)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    outer_loop = None
    if args.controller == "mpc":
        from src.mpc_constraints import MaxAcceleration, MaxVelocity
        from src.payload_mpc import PayloadWaypointMPC, payload_mpc_settings

        try:
            outer_loop = PayloadWaypointMPC(
                payload_mpc_settings(horizon=args.mpc_horizon, period=args.mpc_period),
                constraints=[MaxVelocity(args.max_velocity), MaxAcceleration(tuple(args.max_acceleration))],
                cruise_speed=args.payload_speed,
            )
        except ValueError as error:
            parser.error(str(error))
    simulation = HoverSimulation(environment.target, lidar=lidar, outer_loop=outer_loop)
    initial_solution = getattr(simulation.outer_loop, "last_solution", None)
    if args.nudge:
        simulation.nudge()
    if args.execute:
        simulation.set_payload_goal(args.goal_xy)
    print(f"Excavation: {environment.source_count:,} vertices; scene/sensor uses {len(environment.points):,}.")
    print(f"Local origin in PLY coordinates: {environment.origin}")
    print(f"Hover target [m]: {simulation.target}; assuming PLY units are metres and +Z is up.")
    print(f"Destination [m]: {mission.goal}; endpoint separation {mission.distance:.2f} m.")
    print(f"Ground Z [m]: start {mission.start_ground[2]:.3f}, destination {mission.goal_ground[2]:.3f}.")
    print(f"Initial payload ground offset: {mission.clearance:g} m.")
    if args.execute:
        print(f"Executing payload goal [m]: {simulation.payload_goal}; desired XY speed {args.payload_speed:g} m/s.")
        print("Payload height captured at command time; no obstacle avoidance or terrain following.")
    else:
        print("Holding at start. Use --execute or the Viser execution button for a payload transfer.")
    print(f"LiDAR: {lidar.radius:g} m radius, 10 Hz, accumulated knowledge; no occlusion.")
    print(f"Outer loop: {args.controller}, period {simulation.outer_loop.period:g} s; acceleration commands in +Z-up frame.")
    if args.headless:
        max_error = (simulation.position_error if simulation.payload_goal is None
                     else float(np.linalg.norm(simulation.payload_goal_error)))
        max_payload_speed = float(np.linalg.norm(simulation.payload_velocity[:2]))
        max_swing = float(np.linalg.norm(simulation.state[12:14]))
        max_payload_height_error = 0.0
        solve_times = []
        last_solution = None
        for _ in range(int(np.ceil((args.duration or 30.0) / simulation.dt))):
            simulation.step()
            current_error = (simulation.position_error if simulation.payload_goal is None
                             else float(np.linalg.norm(simulation.payload_goal_error)))
            max_error = max(max_error, current_error)
            max_payload_speed = max(max_payload_speed, float(np.linalg.norm(simulation.payload_velocity[:2])))
            max_swing = max(max_swing, float(np.linalg.norm(simulation.state[12:14])))
            if simulation.payload_goal is not None:
                max_payload_height_error = max(max_payload_height_error, abs(float(simulation.payload_goal_error[2])))
            solution = getattr(simulation.outer_loop, "last_solution", None)
            if solution is not None and solution is not last_solution:
                solve_times.append(solution.solve_time)
                last_solution = solution
        print(json.dumps({
            "time_s": simulation.time,
            "position_m": simulation.state[:3].tolist(),
            "payload_position_m": simulation.payload_position.tolist(),
            "payload_goal_m": None if simulation.payload_goal is None else simulation.payload_goal.tolist(),
            "payload_goal_error_m": None if simulation.payload_goal_error is None else simulation.payload_goal_error.tolist(),
            "payload_velocity_m_s": simulation.payload_velocity.tolist(),
            "payload_settled": simulation.payload_settled,
            "max_payload_xy_speed_m_s": max_payload_speed,
            "swing_rad": simulation.state[12:14].tolist(),
            "swing_rates_rad_s": simulation.state[14:16].tolist(),
            "max_swing_angle_norm_rad": max_swing,
            "max_payload_height_error_m": max_payload_height_error if simulation.payload_goal is not None else None,
            "initial_hover_solve_time_s": initial_solution.solve_time if initial_solution is not None else None,
            "solver_time_median_s": float(np.median(solve_times)) if solve_times else None,
            "solver_time_max_s": max(solve_times) if solve_times else None,
            "error_reference": "drone_hover_target" if simulation.payload_goal is None else "payload_goal",
            "final_error_m": current_error,
            "max_error_m": max_error,
            "speed_m_s": float(np.linalg.norm(simulation.state[3:6])),
            "known_points": len(simulation.known_points),
            "in_range_points": lidar.in_range_count,
            "lidar_scans": lidar.scan_count,
            "last_scan_time_s": lidar.last_scan_time,
            "start_m": mission.start.tolist(),
            "goal_m": mission.goal.tolist(),
            "start_ground_m": mission.start_ground.tolist(),
            "goal_ground_m": mission.goal_ground.tolist(),
        }, indent=2))
    elif args.viewer == "open3d":
        from src.viewer import run_viewer
        run_viewer(environment, simulation, args.duration)
    else:
        from src.viser_viewer import run_viewer
        run_viewer(environment, simulation, args.duration, args.port, mission=mission, terrain=terrain)


if __name__ == "__main__":
    main()
