"""
Runs the simulations behind the paper results figure at each survey speed in SPEEDS and saves the figure, one row per
speed with the velocity step response, route payload path and payload distance to terrain (plot.plot_results), and
the individual figures of each speed (plot.plot_paper), and the wall figure (plot.plot_wall_results).
    python3 paper/paper_results.py
Each speed runs velocity_step.py, route_sim.py (route LQR), route_vel_sim.py (route MPC) and wall_sim.py, logged to
logs/paper/<run>_<speed>mps.csv so no speed overwrites another
"""
import params
import velocity_step
import route_sim
import route_vel_sim
import wall_sim
from log import load_run
from plot import plot_results, plot_paper, plot_wall_results

SPEEDS = (1, 2)  # [m/s] survey speeds, one figure row each
RUNS = ["velocity_step_lqr", "velocity_step_mpc", "route_lqr", "route_vel_mpc"]  # runs the results figure needs
WALL_RUNS = ["wall_lqr", "wall_mpc"]  # runs the wall figure needs


def main():
    runs = {}
    wall_runs = {}
    for speed in SPEEDS:
        print(f"--- {speed} m/s ---")
        params.SPEED = speed  # the sims read params.SPEED when they run
        velocity_step.main()
        route_sim.main()
        route_vel_sim.main()
        wall_sim.main()
        plot_paper()  # individual figures, <figure>_<speed>mps.pdf
        runs[speed] = {name: load_run(name, speed) for name in RUNS}
        wall_runs[speed] = {name: load_run(name, speed) for name in WALL_RUNS}

    plot_results(runs)
    plot_wall_results(wall_runs)


if __name__ == "__main__":
    main()
