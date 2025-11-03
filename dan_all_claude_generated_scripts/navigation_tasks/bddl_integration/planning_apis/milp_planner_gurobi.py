#!/usr/bin/env python3
"""
MILP Path Planner with Gurobi

Uses Gurobi optimizer for robust path planning with obstacle avoidance.
Gurobi license should be at ~/gurobi.lic
"""

import os
import numpy as np
from typing import List, Tuple, Optional, Dict
import warnings


def solve_sequence(
    env,
    waypoints: Optional[List[Tuple[float, float]]] = None,
    num_points: int = 50,
    method: str = 'gurobi',
    max_step_size: float = 1.0,
    obstacle_margin: float = 0.5,
    verbose: bool = False,
    time_limit: float = 30.0
) -> Optional[np.ndarray]:
    """
    Solve path planning using MILP optimization with Gurobi.

    Args:
        env: Environment with obstacles, bounds, start_pos, goal_pos
        waypoints: Optional list of intermediate waypoints to visit
        num_points: Number of waypoints in path
        method: 'gurobi' (main method)
        max_step_size: Maximum distance between consecutive points
        obstacle_margin: Safety margin around obstacles
        verbose: Print solver details
        time_limit: Maximum solver time in seconds

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal, or None if failed
    """
    if method == 'gurobi':
        try:
            return _solve_with_gurobi(
                env, waypoints, num_points, max_step_size,
                obstacle_margin, verbose, time_limit
            )
        except ImportError as e:
            warnings.warn(f"Gurobi not available: {e}. Falling back to simple path.")
            return _generate_straight_line_path(
                np.array(env.start_pos),
                np.array(env.goal_pos),
                num_points
            )
        except Exception as e:
            warnings.warn(f"Gurobi solve failed: {e}")
            return None
    else:
        raise ValueError(f"Unknown method: {method}. Use 'gurobi'.")


def _solve_with_gurobi(
    env,
    waypoints: Optional[List[Tuple[float, float]]],
    num_points: int,
    max_step_size: float,
    obstacle_margin: float,
    verbose: bool,
    time_limit: float
) -> Optional[np.ndarray]:
    """
    Solve using Gurobi optimizer.

    Formulation:
    - Variables: x[i], y[i] for each point
    - Binary variables: z[i,k] for obstacle avoidance
    - Objective: minimize path length
    - Constraints: start/goal, waypoints, obstacles (Big-M), bounds, continuity
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        raise ImportError(
            "Gurobi not installed. Install with: pip install gurobipy\n"
            "Make sure license is at ~/gurobi.lic"
        )

    # Set Gurobi license (respect existing environment variable)
    if 'GRB_LICENSE_FILE' not in os.environ:
        # Only set if not already configured
        gurobi_lic = os.path.expanduser("~/gurobi.lic")
        if os.path.exists(gurobi_lic):
            os.environ['GRB_LICENSE_FILE'] = gurobi_lic

    # Get problem data
    start = np.array(env.start_pos)
    goal = np.array(env.goal_pos)
    obstacles = env.obstacles if hasattr(env, 'obstacles') else []

    # Set up waypoints
    if waypoints is None:
        waypoints = []
    elif not isinstance(waypoints, list):
        waypoints = list(waypoints)

    # Total waypoints including start and goal
    required_points = [start] + [np.array(wp) for wp in waypoints] + [goal]
    n_required = len(required_points)

    # Adjust num_points if needed
    if num_points < n_required:
        num_points = max(n_required * 2, 30)

    # Create model
    model = gp.Model("PathPlanning")

    if not verbose:
        model.Params.OutputFlag = 0

    # Set time limit
    model.Params.TimeLimit = time_limit

    # Decision variables: path points
    x = model.addVars(num_points, lb=env.x_min, ub=env.x_max, name="x")
    y = model.addVars(num_points, lb=env.y_min, ub=env.y_max, name="y")

    # Auxiliary variables for path length
    d = model.addVars(num_points-1, lb=0, name="d")

    # Objective: minimize total path length
    model.setObjective(gp.quicksum(d[i] for i in range(num_points-1)), GRB.MINIMIZE)

    # Constraint 1: Start position
    model.addConstr(x[0] == start[0], "start_x")
    model.addConstr(y[0] == start[1], "start_y")

    # Constraint 2: Goal position
    model.addConstr(x[num_points-1] == goal[0], "goal_x")
    model.addConstr(y[num_points-1] == goal[1], "goal_y")

    # Constraint 3: Waypoints (soft constraints using slack variables)
    if waypoints:
        wp_indices = np.linspace(1, num_points-2, len(waypoints), dtype=int)
        waypoint_tolerance = 1.0  # meters

        for idx, wp in zip(wp_indices, waypoints):
            # Add slack variables for waypoint constraint
            slack = model.addVar(lb=0, name=f"slack_{idx}")

            # Distance from path point to waypoint
            model.addConstr(
                (x[idx] - wp[0]) * (x[idx] - wp[0]) +
                (y[idx] - wp[1]) * (y[idx] - wp[1]) <= waypoint_tolerance**2 + slack,
                f"waypoint_{idx}"
            )

            # Penalize slack in objective
            model.setObjective(
                model.getObjective() + 100 * slack,
                GRB.MINIMIZE
            )

    # Constraint 4: Path length calculation (using L1 norm for linearization)
    # For each segment, d[i] >= |x[i+1] - x[i]| + |y[i+1] - y[i]|
    for i in range(num_points-1):
        dx = x[i+1] - x[i]
        dy = y[i+1] - y[i]

        model.addConstr(d[i] >= dx + dy, f"dist_{i}_1")
        model.addConstr(d[i] >= -dx - dy, f"dist_{i}_2")
        model.addConstr(d[i] >= dx - dy, f"dist_{i}_3")
        model.addConstr(d[i] >= -dx + dy, f"dist_{i}_4")

    # Constraint 5: Max step size
    for i in range(num_points-1):
        model.addConstr(
            (x[i+1] - x[i]) * (x[i+1] - x[i]) +
            (y[i+1] - y[i]) * (y[i+1] - y[i]) <= max_step_size**2,
            f"step_{i}"
        )

    # Constraint 6: Obstacle avoidance using Big-M method
    # For each path point and each obstacle, ensure distance > radius + margin
    # This requires binary variables for disjunctive constraints

    M = 100.0  # Big-M constant (should be larger than environment size)

    # Smartly select obstacles: prioritize those closest to critical positions
    if len(obstacles) > 15:
        # Get critical positions: start, goal, waypoints
        critical_positions = [start, goal] + [np.array(wp) for wp in waypoints]

        # Compute minimum distance from each obstacle to any critical position
        obstacle_distances = []
        for obs in obstacles:
            obs_type, ox, oy, r = obs
            obs_pos = np.array([ox, oy])
            min_dist = min(np.linalg.norm(obs_pos - pos) for pos in critical_positions)
            obstacle_distances.append((min_dist, obs))

        # Sort by distance and take closest ones
        obstacle_distances.sort(key=lambda x: x[0])
        limited_obstacles = [obs for _, obs in obstacle_distances[:15]]
    else:
        limited_obstacles = obstacles

    for i in range(num_points):
        for k, (obs_type, ox, oy, r) in enumerate(limited_obstacles):
            if obs_type == 0:  # Circular obstacle
                # Binary variables for 4 directions
                # At least one direction must be satisfied
                b = model.addVars(4, vtype=GRB.BINARY, name=f"obs_{i}_{k}")

                safe_dist = r + obstacle_margin

                # x[i] >= ox + safe_dist  OR
                # x[i] <= ox - safe_dist  OR
                # y[i] >= oy + safe_dist  OR
                # y[i] <= oy - safe_dist

                model.addConstr(x[i] >= ox + safe_dist - M * (1 - b[0]), f"obs_{i}_{k}_x_pos")
                model.addConstr(x[i] <= ox - safe_dist + M * (1 - b[1]), f"obs_{i}_{k}_x_neg")
                model.addConstr(y[i] >= oy + safe_dist - M * (1 - b[2]), f"obs_{i}_{k}_y_pos")
                model.addConstr(y[i] <= oy - safe_dist + M * (1 - b[3]), f"obs_{i}_{k}_y_neg")

                # At least one must be active
                model.addConstr(gp.quicksum(b[j] for j in range(4)) >= 1, f"obs_{i}_{k}_active")

    # Optimize
    model.optimize()

    # Check solution status
    if model.status == GRB.OPTIMAL:
        # Extract solution
        path = np.array([[x[i].X, y[i].X] for i in range(num_points)])

        if verbose:
            print(f"Gurobi solved optimally in {model.Runtime:.2f}s")
            print(f"Objective value: {model.ObjVal:.2f}")

        return path

    elif model.status == GRB.TIME_LIMIT:
        # Time limit reached, but we might have a feasible solution
        if model.SolCount > 0:
            path = np.array([[x[i].X, y[i].X] for i in range(num_points)])

            if verbose:
                print(f"Gurobi time limit reached. Best solution found:")
                print(f"Objective value: {model.ObjVal:.2f}")

            return path
        else:
            if verbose:
                print("Gurobi time limit reached with no feasible solution")
            return None

    elif model.status == GRB.INFEASIBLE:
        if verbose:
            print("Gurobi: Problem is infeasible")

            # Compute IIS for debugging
            try:
                model.computeIIS()
                print("Infeasible constraints:")
                for c in model.getConstrs():
                    if c.IISConstr:
                        print(f"  {c.ConstrName}")
            except:
                pass

        return None

    else:
        if verbose:
            print(f"Gurobi status: {model.status}")
        return None


def _generate_straight_line_path(
    start: np.ndarray,
    goal: np.ndarray,
    num_points: int
) -> np.ndarray:
    """Generate straight line path as fallback"""
    t = np.linspace(0, 1, num_points)
    path = np.outer(1 - t, start) + np.outer(t, goal)
    return path


# Test function
if __name__ == "__main__":
    print("="*70)
    print("MILP Planner with Gurobi - Test")
    print("="*70)

    # Create mock environment
    class MockEnv:
        def __init__(self):
            self.start_pos = np.array([0.0, 0.0])
            self.goal_pos = np.array([10.0, 10.0])
            self.x_min, self.x_max = -1.0, 11.0
            self.y_min, self.y_max = -1.0, 11.0
            self.obstacles = [
                (0, 5.0, 5.0, 1.0),  # Circle at center
                (0, 3.0, 7.0, 0.8),
                (0, 7.0, 3.0, 0.8),
            ]

        def is_navigable(self, pos):
            pos = np.array(pos)
            if pos[0] < self.x_min or pos[0] > self.x_max:
                return False
            if pos[1] < self.y_min or pos[1] > self.y_max:
                return False

            for obs_type, x, y, r in self.obstacles:
                if np.linalg.norm(pos - np.array([x, y])) < r:
                    return False
            return True

    print("\nTest 1: Simple path with obstacles")
    env = MockEnv()

    try:
        path = solve_sequence(env, num_points=30, verbose=True, time_limit=10.0)

        if path is not None:
            print(f"\n✓ Path found!")
            print(f"  Waypoints: {len(path)}")
            print(f"  Path length: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.2f}m")

            # Visualize
            import matplotlib.pyplot as plt

            plt.figure(figsize=(8, 8))

            # Plot obstacles
            for obs_type, x, y, r in env.obstacles:
                circle = plt.Circle((x, y), r, color='red', alpha=0.3)
                plt.gca().add_patch(circle)

            # Plot path
            plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='MILP Path')
            plt.scatter(path[:, 0], path[:, 1], c='blue', s=30)

            # Plot start/goal
            plt.scatter(*env.start_pos, c='green', s=200, marker='o', label='Start', zorder=5)
            plt.scatter(*env.goal_pos, c='red', s=200, marker='*', label='Goal', zorder=5)

            plt.xlim(env.x_min, env.x_max)
            plt.ylim(env.y_min, env.y_max)
            plt.xlabel('X (m)')
            plt.ylabel('Y (m)')
            plt.title('MILP Path Planning with Gurobi')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.axis('equal')

            output_path = "milp_gurobi_demo.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"  Visualization saved to: {output_path}")

        else:
            print(f"\n✗ No path found")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*70)
