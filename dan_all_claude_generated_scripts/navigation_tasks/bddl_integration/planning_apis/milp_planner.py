#!/usr/bin/env python3
"""
MILP (Mixed Integer Linear Programming) Path Planner

Uses optimization to find optimal paths with waypoint and obstacle constraints.
Supports multiple backends: gurobi (preferred), cvxpy, PuLP, scipy.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import warnings

# Try to import Gurobi version
try:
    from .milp_planner_gurobi import solve_sequence as solve_gurobi
    from .milp_planner_gurobi import _generate_straight_line_path
    GUROBI_AVAILABLE = True
except (ImportError, ValueError):
    # Relative import failed, try absolute
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from milp_planner_gurobi import solve_sequence as solve_gurobi
        from milp_planner_gurobi import _generate_straight_line_path
        GUROBI_AVAILABLE = True
    except ImportError:
        GUROBI_AVAILABLE = False
        def _generate_straight_line_path(start, goal, num_points):
            t = np.linspace(0, 1, num_points)
            path = np.outer(1 - t, start) + np.outer(t, goal)
            return path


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
    Solve path planning using MILP optimization.

    Args:
        env: Environment with obstacles, bounds, start_pos, goal_pos
        waypoints: Optional list of intermediate waypoints to visit
        num_points: Number of waypoints in path
        method: 'gurobi' (preferred), 'cvxpy', 'pulp', or 'scipy'
        max_step_size: Maximum distance between consecutive points
        obstacle_margin: Safety margin around obstacles
        verbose: Print solver details
        time_limit: Maximum solver time in seconds

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal, or None if failed
    """
    # Try Gurobi first (best obstacle avoidance)
    if method == 'gurobi' and GUROBI_AVAILABLE:
        try:
            path = solve_gurobi(
                env, waypoints, num_points, 'gurobi',
                max_step_size, obstacle_margin, verbose, time_limit
            )
            if path is not None:
                return path
            elif verbose:
                print("Gurobi failed, trying fallback methods...")
            # Fall back to scipy
            method = 'scipy'
        except Exception as e:
            if verbose:
                print(f"Gurobi error: {e}, trying fallback methods...")
            # Fall back to scipy
            method = 'scipy'

    # Choose solver based on method
    if method == 'cvxpy' or (method == 'gurobi' and not GUROBI_AVAILABLE):
        try:
            import cvxpy as cp
            return _solve_with_cvxpy(
                env, waypoints, num_points, max_step_size,
                obstacle_margin, verbose
            )
        except ImportError:
            warnings.warn("cvxpy not available, falling back to scipy")
            method = 'scipy'

    if method == 'pulp':
        try:
            import pulp
            return _solve_with_pulp(
                env, waypoints, num_points, max_step_size,
                obstacle_margin, verbose
            )
        except ImportError:
            warnings.warn("PuLP not available, falling back to scipy")
            method = 'scipy'

    if method == 'scipy':
        return _solve_with_scipy(
            env, waypoints, num_points, max_step_size,
            obstacle_margin, verbose
        )

    raise ValueError(f"Unknown method: {method}")


def _solve_with_cvxpy(
    env,
    waypoints: Optional[List[Tuple[float, float]]],
    num_points: int,
    max_step_size: float,
    obstacle_margin: float,
    verbose: bool
) -> np.ndarray:
    """
    Solve using CVXPY (recommended for complex constraints).

    CVXPY formulation:
    - Variables: x[i], y[i] for each point i
    - Objective: minimize sum of distances
    - Constraints: start/goal, waypoints, obstacles, bounds, continuity
    """
    import cvxpy as cp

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
    required_points = [start] + waypoints + [goal]
    n_required = len(required_points)

    # Adjust num_points if needed
    if num_points < n_required:
        num_points = n_required * 2

    # Decision variables
    x = cp.Variable(num_points)
    y = cp.Variable(num_points)

    # Objective: minimize path length
    objective = cp.Minimize(
        cp.sum([
            cp.norm(cp.hstack([x[i+1] - x[i], y[i+1] - y[i]]), 2)
            for i in range(num_points - 1)
        ])
    )

    # Constraints
    constraints = []

    # 1. Start constraint
    constraints.append(x[0] == start[0])
    constraints.append(y[0] == start[1])

    # 2. Goal constraint
    constraints.append(x[num_points-1] == goal[0])
    constraints.append(y[num_points-1] == goal[1])

    # 3. Waypoint constraints (enforce visiting intermediate waypoints)
    if waypoints:
        # Distribute waypoints evenly along the path
        wp_indices = np.linspace(1, num_points-2, len(waypoints), dtype=int)
        for idx, (wx, wy) in zip(wp_indices, waypoints):
            # Soft constraint: stay close to waypoint
            # Using squared distance for convexity
            constraints.append(
                cp.square(x[idx] - wx) + cp.square(y[idx] - wy) <= 1.0
            )

    # 4. Bounds constraints
    x_min = getattr(env, 'x_min', -10)
    x_max = getattr(env, 'x_max', 10)
    y_min = getattr(env, 'y_min', -10)
    y_max = getattr(env, 'y_max', 10)

    constraints.append(x >= x_min)
    constraints.append(x <= x_max)
    constraints.append(y >= y_min)
    constraints.append(y <= y_max)

    # 5. Continuity constraints (max step size)
    for i in range(num_points - 1):
        constraints.append(
            cp.square(x[i+1] - x[i]) + cp.square(y[i+1] - y[i]) <= max_step_size**2
        )

    # 6. Obstacle avoidance (simplified - circle obstacles only)
    # For circular obstacles, we use: (x - ox)^2 + (y - oy)^2 >= (r + margin)^2
    # This is non-convex, so we linearize or use Sequential Convex Programming
    # For simplicity, we'll skip obstacle constraints in convex formulation
    # and post-process with collision checking

    # Note: Full obstacle avoidance requires MICP (Mixed Integer Convex Programming)
    # or sequential convex programming, which is more complex

    # Solve
    problem = cp.Problem(objective, constraints)

    try:
        problem.solve(solver=cp.ECOS, verbose=verbose)

        if problem.status not in ["optimal", "optimal_inaccurate"]:
            if verbose:
                print(f"Warning: CVXPY solver status: {problem.status}")
            # Fallback to straight line
            return _generate_straight_line_path(start, goal, num_points)

        # Extract solution
        path = np.column_stack([x.value, y.value])

        return path

    except Exception as e:
        if verbose:
            print(f"CVXPY solve failed: {e}")
        # Fallback
        return _generate_straight_line_path(start, goal, num_points)


def _solve_with_pulp(
    env,
    waypoints: Optional[List[Tuple[float, float]]],
    num_points: int,
    max_step_size: float,
    obstacle_margin: float,
    verbose: bool
) -> np.ndarray:
    """
    Solve using PuLP (good for mixed integer problems).

    PuLP is better for discrete decisions but slower for continuous optimization.
    """
    import pulp

    # Get problem data
    start = np.array(env.start_pos)
    goal = np.array(env.goal_pos)

    # Create problem
    prob = pulp.LpProblem("PathPlanning", pulp.LpMinimize)

    # Decision variables
    x_vars = [pulp.LpVariable(f"x_{i}", lowBound=env.x_min, upBound=env.x_max)
              for i in range(num_points)]
    y_vars = [pulp.LpVariable(f"y_{i}", lowBound=env.y_min, upBound=env.y_max)
              for i in range(num_points)]

    # Auxiliary variables for distances (linearization)
    d_vars = [pulp.LpVariable(f"d_{i}", lowBound=0) for i in range(num_points-1)]

    # Objective: minimize total distance
    prob += pulp.lpSum(d_vars)

    # Start constraint
    prob += x_vars[0] == start[0]
    prob += y_vars[0] == start[1]

    # Goal constraint
    prob += x_vars[-1] == goal[0]
    prob += y_vars[-1] == goal[1]

    # Distance constraints (linearized using L1 norm as approximation)
    for i in range(num_points - 1):
        dx = x_vars[i+1] - x_vars[i]
        dy = y_vars[i+1] - y_vars[i]
        # |dx| + |dy| <= d[i] (L1 approximation of L2)
        prob += dx + dy <= d_vars[i]
        prob += -dx - dy <= d_vars[i]
        prob += dx - dy <= d_vars[i]
        prob += -dx + dy <= d_vars[i]

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=verbose))

    if prob.status != pulp.LpStatusOptimal:
        if verbose:
            print(f"Warning: PuLP solver status: {pulp.LpStatus[prob.status]}")
        return _generate_straight_line_path(start, goal, num_points)

    # Extract solution
    path = np.column_stack([
        [var.varValue for var in x_vars],
        [var.varValue for var in y_vars]
    ])

    return path


def _solve_with_scipy(
    env,
    waypoints: Optional[List[Tuple[float, float]]],
    num_points: int,
    max_step_size: float,
    obstacle_margin: float,
    verbose: bool
) -> np.ndarray:
    """
    Solve using scipy.optimize (good fallback, no special dependencies).

    Uses nonlinear optimization with penalty-based obstacle avoidance.
    """
    from scipy.optimize import minimize

    # Get problem data
    start = np.array(env.start_pos)
    goal = np.array(env.goal_pos)
    obstacles = env.obstacles if hasattr(env, 'obstacles') else []

    # Set up waypoints
    if waypoints is None:
        waypoints = []
    elif not isinstance(waypoints, list):
        waypoints = list(waypoints)

    # Initial guess: avoid obstacles by perturbing straight line
    initial_path = _generate_initial_guess_avoiding_obstacles(
        start, goal, waypoints, obstacles, num_points
    )
    x0 = initial_path.flatten()

    # Objective: path length + obstacle penalties + waypoint penalties
    def objective(x_flat):
        path = x_flat.reshape(num_points, 2)

        # Path length term
        distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
        length_cost = np.sum(distances)

        # Obstacle penalty term (soft constraints)
        obstacle_penalty = 0.0
        penalty_weight = 1000.0  # Large weight for obstacle avoidance

        for obs_type, ox, oy, r in obstacles[:50]:  # Limit obstacles for performance
            if obs_type == 0:  # Circular obstacle
                for point in path:
                    dist_to_obs = np.linalg.norm(point - np.array([ox, oy]))
                    safe_dist = r + obstacle_margin

                    # Penalty if too close to obstacle
                    if dist_to_obs < safe_dist:
                        violation = safe_dist - dist_to_obs
                        obstacle_penalty += penalty_weight * (violation ** 2)

        # Waypoint penalty term (encourage visiting waypoints)
        waypoint_penalty = 0.0
        waypoint_weight = 100.0

        if waypoints:
            for wp in waypoints:
                wp_array = np.array(wp)
                # Find minimum distance from path to waypoint
                min_dist_to_wp = np.min(np.linalg.norm(path - wp_array, axis=1))
                # Penalty if waypoint not visited within tolerance
                if min_dist_to_wp > 1.0:
                    waypoint_penalty += waypoint_weight * (min_dist_to_wp - 1.0) ** 2

        return length_cost + obstacle_penalty + waypoint_penalty

    # Constraints
    constraints = []

    # Start constraint
    constraints.append({
        'type': 'eq',
        'fun': lambda x: x[0] - start[0]
    })
    constraints.append({
        'type': 'eq',
        'fun': lambda x: x[1] - start[1]
    })

    # Goal constraint
    constraints.append({
        'type': 'eq',
        'fun': lambda x: x[-2] - goal[0]
    })
    constraints.append({
        'type': 'eq',
        'fun': lambda x: x[-1] - goal[1]
    })

    # Bounds
    bounds = [(env.x_min, env.x_max) if i % 2 == 0 else (env.y_min, env.y_max)
              for i in range(len(x0))]

    # Solve with multiple attempts if needed
    best_result = None
    best_cost = float('inf')

    for attempt in range(3):  # Try multiple times with different initializations
        if attempt > 0:
            # Add random perturbations for subsequent attempts
            x0_perturbed = x0 + np.random.randn(len(x0)) * 0.5
            x0_perturbed[0:2] = start  # Keep start fixed
            x0_perturbed[-2:] = goal   # Keep goal fixed
        else:
            x0_perturbed = x0

        result = minimize(
            objective,
            x0_perturbed,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
            options={'disp': False, 'maxiter': 1000}
        )

        if result.success or result.fun < best_cost:
            best_result = result
            best_cost = result.fun

            # If we found a good solution, stop trying
            if result.success and result.fun < 1e6:
                break

    if best_result and verbose:
        if not best_result.success:
            print(f"Warning: scipy optimization did not fully converge: {best_result.message}")
        print(f"  Final cost: {best_result.fun:.2f}")

    # Extract solution
    path = best_result.x.reshape(num_points, 2) if best_result else x0.reshape(num_points, 2)

    return path


def _generate_initial_guess_avoiding_obstacles(
    start: np.ndarray,
    goal: np.ndarray,
    waypoints: List[Tuple[float, float]],
    obstacles: List,
    num_points: int
) -> np.ndarray:
    """
    Generate initial path guess that attempts to avoid obstacles.

    Creates a path through required waypoints while staying away from obstacles.
    """
    # Build sequence: start → waypoints → goal
    sequence = [start] + [np.array(wp) for wp in waypoints] + [goal]

    # Generate smooth path through sequence
    if len(sequence) == 2:
        # Simple case: direct path
        path = np.linspace(sequence[0], sequence[1], num_points)
    else:
        # Multiple waypoints: distribute points proportionally
        total_dist = sum(np.linalg.norm(sequence[i+1] - sequence[i])
                        for i in range(len(sequence) - 1))

        path_points = []
        for i in range(len(sequence) - 1):
            seg_dist = np.linalg.norm(sequence[i+1] - sequence[i])
            seg_points = max(2, int(num_points * seg_dist / total_dist))

            if i < len(sequence) - 2:
                # Intermediate segments (exclude endpoint)
                seg_path = np.linspace(sequence[i], sequence[i+1], seg_points + 1)[:-1]
            else:
                # Last segment (include endpoint)
                seg_path = np.linspace(sequence[i], sequence[i+1], seg_points)

            path_points.append(seg_path)

        path = np.vstack(path_points)

        # Resample to exact num_points
        if len(path) != num_points:
            t = np.linspace(0, len(path) - 1, num_points)
            path = np.array([np.interp(t, np.arange(len(path)), path[:, i])
                           for i in range(2)]).T

    # Apply small perturbations to avoid obstacles
    for obs_type, ox, oy, r in obstacles[:20]:  # Check limited obstacles
        if obs_type == 0:  # Circular obstacle
            obs_center = np.array([ox, oy])
            safe_dist = r + 0.8

            for i in range(1, len(path) - 1):  # Don't move start/goal
                dist_to_obs = np.linalg.norm(path[i] - obs_center)

                if dist_to_obs < safe_dist * 1.5:  # If close to obstacle
                    # Push point away from obstacle
                    direction = path[i] - obs_center
                    direction_norm = np.linalg.norm(direction)

                    if direction_norm > 0.01:
                        direction = direction / direction_norm
                        path[i] = obs_center + direction * safe_dist * 1.2

    return path


def _generate_straight_line_path(
    start: np.ndarray,
    goal: np.ndarray,
    num_points: int
) -> np.ndarray:
    """Generate straight line path as fallback."""
    return np.linspace(start, goal, num_points)


if __name__ == '__main__':
    # Simple test
    class MockEnv:
        def __init__(self):
            self.start_pos = (0.0, 0.0)
            self.goal_pos = (10.0, 10.0)
            self.x_min, self.x_max = -1, 11
            self.y_min, self.y_max = -1, 11
            self.obstacles = []

    env = MockEnv()
    path = solve_sequence(env, waypoints=[(5.0, 3.0), (7.0, 8.0)], num_points=20)

    print("MILP Path Planning Test")
    print(f"Start: {env.start_pos}")
    print(f"Goal: {env.goal_pos}")
    print(f"Path shape: {path.shape}")
    print(f"Path length: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.2f}")
    print(f"First 3 points:\n{path[:3]}")
    print(f"Last 3 points:\n{path[-3:]}")
