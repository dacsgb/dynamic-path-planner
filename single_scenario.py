import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from environment import Env
from planner import TimeHybridAStar
from optimizer import TEB
from experiment_utils import generate_random_obstacles, sample_free_state

def visualize_scenario(env, path, optimized_path, xlim, ylim):
    """
    Visualizes the planned and optimized paths with an animation showing
    the robot and dynamic obstacles moving through time.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.6)

    # Draw static obstacles
    for ox, oy, r in env.static:
        ax.add_patch(plt.Circle((ox, oy), r, color='gray', alpha=0.4, label='Static' if ox == env.static[0][0] else ""))

    # Plot full paths for reference
    ax.plot(path[:, 0], path[:, 1], 'r--', alpha=0.4, label='Initial Path (Hybrid A*)')
    ax.plot(optimized_path[:, 0], optimized_path[:, 1], 'b-', alpha=0.6, label='Optimized Path (TEB)')

    # Animated elements: Robot and Dynamic Obstacles
    robot_marker, = ax.plot([], [], 'go', markersize=10, label='Robot')
    dyn_patches = [plt.Circle((0, 0), o.r, color='red', alpha=0.6, label='Dynamic' if o.r == env.dyn[0].r else "") for o in env.dyn]
    for patch in dyn_patches:
        ax.add_patch(patch)

    def update(frame):
        state = optimized_path[frame]
        t = state[3]
        robot_marker.set_data([state[0]], [state[1]])

        # Update marker color based on collision status (SDF <= 0)
        if env.collision(state[0], state[1], t):
            robot_marker.set_color('red')
        else:
            robot_marker.set_color('green')

        for i, o in enumerate(env.dyn):
            dyn_patches[i].center = o.pos(t)
        return [robot_marker] + dyn_patches

    ani = FuncAnimation(fig, update, frames=len(optimized_path), interval=100, blit=True)
    plt.legend(loc='upper right')
    plt.title("Path Planning Execution Over Time")
    plt.show()

def run_single_scenario():
    """
    Runs a single simulation scenario for the path planning pipeline:
    1. Generate random obstacles.
    2. Sample valid start and goal positions.
    3. Plan a path using Time-Hybrid A*.
    4. Optimize the path using TEB.
    """
    # Configuration
    xlim = (-50, 50)
    ylim = (-50, 50)
    n_static = 10
    n_dynamic = 5
    inflation = 0.5

    # 1. Environment Setup
    print("--- Environment Setup ---")
    static, dynamic = generate_random_obstacles(n_static, n_dynamic, xlim, ylim)
    env = Env(static, dynamic, inflation=inflation)
    print(f"Generated {n_static} static and {n_dynamic} dynamic obstacles.")

    # 2. State Sampling
    try:
        start = (40, 40, np.pi/2) #sample_free_state(env, xlim, ylim)
        goal =  (-40, -40, 0) #sample_free_state(env, xlim, ylim)
    except RuntimeError as e:
        print(f"Failed to setup scenario: {e}")
        return

    print(f"Start State (x, y, theta): {np.round(start, 2)}")
    print(f"Goal State (x, y, theta):  {np.round(goal, 2)}")

    # 3. Path Planning (Hybrid A*)
    print("\n--- Planning (Time-Hybrid A*) ---")
    planner = TimeHybridAStar(env)
    start_time = time.time()
    path = planner.plan(start, goal)
    end_time = time.time()

    if path is None:
        print("Hybrid A* failed to find a path in this scenario.")
        return

    print(f"Success! Path found in {end_time - start_time:.4f} seconds.")
    print(f"Path contains {len(path)} waypoints.")

    # 4. Optimization (TEB)
    print("\n--- Optimization (TEB) ---")
    optimizer = TEB(env)
    start_time = time.time()
    optimized_path = optimizer.optimize(path)
    end_time = time.time()

    if optimized_path is not None and len(optimized_path) > 0:
        print(f"Success! Optimized in {end_time - start_time:.4f} seconds.")
        print("\nTrajectory snippet (x, y, theta, t):")
        for waypoint in optimized_path[:5]:
            print(f"  {np.round(waypoint, 2)}")

        # 5. Visualization
        visualize_scenario(env, path, optimized_path, xlim, ylim)
    else:
        print("TEB Optimization failed or returned an empty path.")

if __name__ == "__main__":
    run_single_scenario()