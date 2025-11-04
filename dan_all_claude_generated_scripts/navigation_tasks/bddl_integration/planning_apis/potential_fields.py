#!/usr/bin/env python3
"""
Potential Fields Path Planner

Reactive navigation using artificial potential fields.
Combines attractive forces (toward goal) and repulsive forces (from obstacles).

Advantages:
- Fast, real-time planning
- Smooth trajectories
- Simple and intuitive

Limitations:
- Can get stuck in local minima
- Not complete (may fail even if path exists)
- Requires obstacle positions
"""

import numpy as np
from typing import List, Tuple, Optional, Any


def attractive_force(position: np.ndarray, goal: np.ndarray, k_att: float = 1.0) -> np.ndarray:
    """
    Compute attractive force toward goal.

    F_att = -k_att * (position - goal)

    Args:
        position: Current position
        goal: Goal position
        k_att: Attractive gain

    Returns:
        Attractive force vector
    """
    return -k_att * (position - goal)


def repulsive_force(
    position: np.ndarray,
    obstacles: List[Tuple[int, float, float, float]],
    k_rep: float = 10.0,
    d_influence: float = 2.0
) -> np.ndarray:
    """
    Compute repulsive force from obstacles.

    F_rep = k_rep * (1/d - 1/d_influence) * (1/d^2) * direction

    Args:
        position: Current position
        obstacles: List of (type, x, y, radius) tuples
        k_rep: Repulsive gain
        d_influence: Influence distance (obstacles beyond this have no effect)

    Returns:
        Repulsive force vector
    """
    force = np.zeros(2)

    for obs_type, x, y, r in obstacles:
        obs_pos = np.array([x, y])
        diff = position - obs_pos
        distance = np.linalg.norm(diff)

        # Distance to obstacle surface
        dist_to_surface = distance - r

        # Only apply force if within influence distance
        if dist_to_surface < d_influence and dist_to_surface > 0:
            direction = diff / distance  # Unit vector away from obstacle

            magnitude = k_rep * (1.0 / dist_to_surface - 1.0 / d_influence) / (dist_to_surface ** 2)
            force += magnitude * direction

    return force


def total_force(
    position: np.ndarray,
    goal: np.ndarray,
    obstacles: List[Tuple[int, float, float, float]],
    k_att: float = 1.0,
    k_rep: float = 10.0,
    d_influence: float = 2.0
) -> np.ndarray:
    """
    Compute total force (attractive + repulsive).

    Args:
        position: Current position
        goal: Goal position
        obstacles: List of obstacles
        k_att: Attractive gain
        k_rep: Repulsive gain
        d_influence: Repulsive influence distance

    Returns:
        Total force vector
    """
    f_att = attractive_force(position, goal, k_att)
    f_rep = repulsive_force(position, obstacles, k_rep, d_influence)

    return f_att + f_rep


def potential_fields_plan(
    env: Any,
    start: Optional[np.ndarray] = None,
    goal: Optional[np.ndarray] = None,
    k_att: float = 1.0,
    k_rep: float = 10.0,
    d_influence: float = 2.0,
    step_size: float = 0.1,
    max_iterations: int = 10000,
    goal_tolerance: float = 0.3,
    min_force_threshold: float = 0.01,
    escape_attempts: int = 5
) -> Optional[np.ndarray]:
    """
    Plan path using artificial potential fields.

    Args:
        env: Environment with obstacles and bounds
        start: Start position (default: env.start_pos)
        goal: Goal position (default: env.goal_pos)
        k_att: Attractive gain
        k_rep: Repulsive gain
        d_influence: Repulsive influence distance
        step_size: Step size for gradient descent
        max_iterations: Maximum iterations
        goal_tolerance: Distance to goal for success
        min_force_threshold: Minimum force to continue (for local minima detection)
        escape_attempts: Number of random jumps to escape local minima

    Returns:
        Path as (N, 2) array, or None if failed
    """
    # Use env positions if not provided
    if start is None:
        start = env.start_pos
    if goal is None:
        goal = env.goal_pos

    position = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)

    path = [position.copy()]
    stuck_counter = 0
    escape_counter = 0

    for iteration in range(max_iterations):
        # Check if goal reached
        if np.linalg.norm(position - goal) < goal_tolerance:
            path.append(goal)
            return np.array(path)

        # Compute force
        force = total_force(position, goal, env.obstacles, k_att, k_rep, d_influence)

        # Check if stuck (force too small)
        if np.linalg.norm(force) < min_force_threshold:
            stuck_counter += 1

            # Try to escape local minimum
            if stuck_counter > 20 and escape_counter < escape_attempts:
                # Random jump
                escape_vector = np.random.randn(2) * 0.5
                position = position + escape_vector

                # Make sure still in bounds
                position[0] = np.clip(position[0], env.x_min, env.x_max)
                position[1] = np.clip(position[1], env.y_min, env.y_max)

                escape_counter += 1
                stuck_counter = 0
                continue

            if stuck_counter > 50:
                # Really stuck
                return None

        else:
            stuck_counter = 0

        # Move in direction of force
        direction = force / np.linalg.norm(force) if np.linalg.norm(force) > 1e-6 else np.zeros(2)
        new_position = position + step_size * direction

        # Check bounds
        new_position[0] = np.clip(new_position[0], env.x_min, env.x_max)
        new_position[1] = np.clip(new_position[1], env.y_min, env.y_max)

        # Check if navigable
        if not env.is_navigable(new_position):
            # Try smaller step
            new_position = position + (step_size * 0.5) * direction

            if not env.is_navigable(new_position):
                # Still in collision, try random perturbation
                perturbation = np.random.randn(2) * 0.1
                new_position = position + perturbation

                if not env.is_navigable(new_position):
                    # Skip this iteration
                    continue

        position = new_position
        path.append(position.copy())

        # Downsample if path getting too long
        if len(path) > 1000:
            path = path[::2]

    # Failed to reach goal
    return None


def solve_sequence(
    env: Any,
    waypoints: Optional[List[Tuple[float, float]]] = None,
    **kwargs
) -> Optional[np.ndarray]:
    """
    Solve multi-waypoint sequence using potential fields.

    Args:
        env: Environment
        waypoints: Optional intermediate waypoints
        **kwargs: Additional arguments for potential_fields_plan()

    Returns:
        Complete path, or None
    """
    if waypoints is None or len(waypoints) == 0:
        # Single segment
        return potential_fields_plan(env, **kwargs)

    # Multi-segment
    full_path = []
    sequence = [env.start_pos] + list(waypoints) + [env.goal_pos]

    for i in range(len(sequence) - 1):
        segment_start = np.array(sequence[i], dtype=float)
        segment_goal = np.array(sequence[i + 1], dtype=float)

        segment_path = potential_fields_plan(env, start=segment_start, goal=segment_goal, **kwargs)

        if segment_path is None:
            return None

        if len(full_path) == 0:
            full_path.append(segment_path)
        else:
            full_path.append(segment_path[1:])

    return np.vstack(full_path)


def smooth_path(path: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Smooth path using moving average.

    Args:
        path: Input path (N, 2)
        window_size: Window size for smoothing

    Returns:
        Smoothed path
    """
    if path is None or len(path) < window_size:
        return path

    smoothed = path.copy()

    for i in range(window_size, len(path) - window_size):
        smoothed[i] = np.mean(path[i - window_size:i + window_size + 1], axis=0)

    return smoothed


# Convenience interface
def solve(env: Any, smooth: bool = True, **kwargs) -> Optional[np.ndarray]:
    """
    Solve planning problem with potential fields.

    Args:
        env: Environment
        smooth: Whether to smooth the path
        **kwargs: Additional arguments

    Returns:
        Path as (N, 2) array, or None
    """
    path = potential_fields_plan(env, **kwargs)

    if path is not None and smooth:
        path = smooth_path(path, window_size=3)

    return path


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("Potential Fields Path Planner")
    print("=" * 70)

    # Create test environment
    class MockEnv:
        def __init__(self):
            self.start_pos = np.array([0.0, 0.0])
            self.goal_pos = np.array([10.0, 10.0])
            self.x_min, self.x_max = -1.0, 11.0
            self.y_min, self.y_max = -1.0, 11.0
            self.obstacles = [
                (0, 5.0, 5.0, 1.2),
                (0, 3.0, 7.0, 0.6),
                (0, 7.0, 3.0, 0.6),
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

    # Test
    print("\nTest 1: Potential Fields Planning")
    env = MockEnv()

    path = solve(env, k_att=1.0, k_rep=15.0, d_influence=2.5, step_size=0.1)

    if path is not None:
        print(f"✓ Path found!")
        print(f"  Waypoints: {len(path)}")
        print(f"  Path length: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.2f}m")

        # Visualize
        plt.figure(figsize=(8, 8))

        # Plot obstacles
        for obs_type, x, y, r in env.obstacles:
            circle = plt.Circle((x, y), r, color='red', alpha=0.3)
            plt.gca().add_patch(circle)

            # Show influence region
            influence_circle = plt.Circle((x, y), r + 2.5, color='orange',
                                         fill=False, linewidth=1, linestyle='--', alpha=0.3)
            plt.gca().add_patch(influence_circle)

        # Plot path
        plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='Potential Fields Path')
        plt.scatter(path[::10, 0], path[::10, 1], c='blue', s=20, alpha=0.5)

        # Plot start/goal
        plt.scatter(*env.start_pos, c='green', s=200, marker='o', label='Start', zorder=5)
        plt.scatter(*env.goal_pos, c='red', s=200, marker='*', label='Goal', zorder=5)

        plt.xlim(env.x_min, env.x_max)
        plt.ylim(env.y_min, env.y_max)
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('Potential Fields Path Planning')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

        output_path = "potential_fields_demo.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Visualization saved to: {output_path}")

    else:
        print(f"✗ Path not found (may be stuck in local minimum)")

    print("\n" + "=" * 70)
