#!/usr/bin/env python3
"""
RRT* (Rapidly-exploring Random Tree Star) Path Planner

Optimal sampling-based planning algorithm that improves upon basic RRT.
Asymptotically optimal: converges to optimal path given infinite time.

Key improvements over RRT:
1. Rewiring: Improves tree structure by rewiring connections
2. Near neighbors: Considers multiple connection candidates
3. Cost-based selection: Chooses paths based on cost, not just connectivity
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt


class Node:
    """Tree node for RRT*"""

    def __init__(self, position: np.ndarray, parent: Optional['Node'] = None):
        self.position = np.array(position, dtype=float)
        self.parent = parent
        self.cost = 0.0 if parent is None else parent.cost + np.linalg.norm(position - parent.position)
        self.children: List['Node'] = []

    def __repr__(self):
        return f"Node({self.position}, cost={self.cost:.2f})"


def rrt_star(
    env: Any,
    start: Optional[np.ndarray] = None,
    goal: Optional[np.ndarray] = None,
    max_iterations: int = 10000,
    step_size: float = 0.5,
    goal_bias: float = 0.1,
    rewire_radius: float = 1.5,
    goal_tolerance: float = 0.5
) -> Optional[np.ndarray]:
    """
    RRT* path planner implementation.

    Args:
        env: Environment with is_navigable() method and bounds
        start: Start position (default: env.start_pos)
        goal: Goal position (default: env.goal_pos)
        max_iterations: Maximum number of iterations
        step_size: Maximum distance to extend tree
        goal_bias: Probability of sampling goal (0-1)
        rewire_radius: Radius for rewiring neighbors
        goal_tolerance: Distance to goal for success

    Returns:
        Path as (N, 2) numpy array, or None if no path found
    """
    # Use env positions if not provided
    if start is None:
        start = env.start_pos
    if goal is None:
        goal = env.goal_pos

    start = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)

    # Initialize tree
    root = Node(start, parent=None)
    nodes = [root]
    best_goal_node = None
    best_cost = float('inf')

    # RRT* main loop
    for iteration in range(max_iterations):
        # Sample random point (with goal bias)
        if np.random.random() < goal_bias:
            sample = goal
        else:
            sample = np.array([
                np.random.uniform(env.x_min, env.x_max),
                np.random.uniform(env.y_min, env.y_max)
            ])

        # Find nearest node
        nearest_node = min(nodes, key=lambda n: np.linalg.norm(n.position - sample))

        # Steer towards sample
        direction = sample - nearest_node.position
        distance = np.linalg.norm(direction)

        if distance > step_size:
            direction = direction / distance * step_size
            new_position = nearest_node.position + direction
        else:
            new_position = sample

        # Check if new position is valid
        if not env.is_navigable(new_position):
            continue

        # Check if path to new position is collision-free
        if not check_line_collision(env, nearest_node.position, new_position):
            continue

        # Find near neighbors for connection and rewiring
        near_nodes = find_near_nodes(nodes, new_position, rewire_radius)

        # Choose best parent from near neighbors
        best_parent = nearest_node
        min_cost = nearest_node.cost + np.linalg.norm(new_position - nearest_node.position)

        for near_node in near_nodes:
            potential_cost = near_node.cost + np.linalg.norm(new_position - near_node.position)

            if potential_cost < min_cost:
                # Check if path is collision-free
                if check_line_collision(env, near_node.position, new_position):
                    best_parent = near_node
                    min_cost = potential_cost

        # Create new node with best parent
        new_node = Node(new_position, parent=best_parent)
        new_node.cost = min_cost
        best_parent.children.append(new_node)
        nodes.append(new_node)

        # Rewire tree: check if nearby nodes would have lower cost through new node
        for near_node in near_nodes:
            if near_node is best_parent:
                continue

            potential_cost = new_node.cost + np.linalg.norm(near_node.position - new_position)

            if potential_cost < near_node.cost:
                # Check if path is collision-free
                if check_line_collision(env, new_position, near_node.position):
                    # Rewire: change parent
                    if near_node.parent:
                        near_node.parent.children.remove(near_node)

                    near_node.parent = new_node
                    new_node.children.append(near_node)

                    # Update cost and propagate to descendants
                    update_cost_recursive(near_node, potential_cost)

        # Check if we reached goal
        if np.linalg.norm(new_position - goal) <= goal_tolerance:
            if new_node.cost < best_cost:
                best_goal_node = new_node
                best_cost = new_node.cost

    # Extract path if goal reached
    if best_goal_node is not None:
        path = extract_path(best_goal_node)

        # Add actual goal position at the end
        if np.linalg.norm(path[-1] - goal) > 0.01:
            path = np.vstack([path, goal])

        return path

    return None


def find_near_nodes(nodes: List[Node], position: np.ndarray, radius: float) -> List[Node]:
    """
    Find all nodes within radius of position.

    Args:
        nodes: List of tree nodes
        position: Query position
        radius: Search radius

    Returns:
        List of nodes within radius
    """
    near_nodes = []
    for node in nodes:
        if np.linalg.norm(node.position - position) <= radius:
            near_nodes.append(node)
    return near_nodes


def update_cost_recursive(node: Node, new_cost: float):
    """
    Update node cost and propagate to all descendants.

    Args:
        node: Node to update
        new_cost: New cost value
    """
    cost_diff = new_cost - node.cost
    node.cost = new_cost

    # Propagate to children
    for child in node.children:
        update_cost_recursive(child, child.cost + cost_diff)


def check_line_collision(env: Any, p1: np.ndarray, p2: np.ndarray, resolution: float = 0.01) -> bool:
    """
    Check if line segment is collision-free.

    Args:
        env: Environment with is_navigable() method
        p1: Start point
        p2: End point
        resolution: Sampling resolution in meters

    Returns:
        True if collision-free, False otherwise
    """
    distance = np.linalg.norm(p2 - p1)

    if distance < 1e-6:
        return env.is_navigable(p1)

    num_checks = int(np.ceil(distance / resolution))

    for i in range(num_checks + 1):
        t = i / num_checks if num_checks > 0 else 0
        point = (1 - t) * p1 + t * p2

        if not env.is_navigable(point):
            return False

    return True


def extract_path(goal_node: Node) -> np.ndarray:
    """
    Extract path from root to goal node.

    Args:
        goal_node: Goal node in tree

    Returns:
        Path as (N, 2) array
    """
    path = []
    current = goal_node

    while current is not None:
        path.append(current.position)
        current = current.parent

    # Reverse to get start → goal order
    path = path[::-1]

    return np.array(path)


def solve_sequence(
    env: Any,
    waypoints: Optional[List[Tuple[float, float]]] = None,
    **kwargs
) -> Optional[np.ndarray]:
    """
    Solve multi-waypoint sequence using RRT*.

    Args:
        env: Environment
        waypoints: Optional intermediate waypoints
        **kwargs: Additional arguments for rrt_star()

    Returns:
        Complete path through all waypoints, or None
    """
    if waypoints is None or len(waypoints) == 0:
        # Single segment: start → goal
        return rrt_star(env, **kwargs)

    # Multi-segment: start → wp1 → wp2 → ... → goal
    full_path = []

    # Build sequence
    sequence = [env.start_pos] + list(waypoints) + [env.goal_pos]

    for i in range(len(sequence) - 1):
        segment_start = np.array(sequence[i], dtype=float)
        segment_goal = np.array(sequence[i + 1], dtype=float)

        # Solve segment
        segment_path = rrt_star(env, start=segment_start, goal=segment_goal, **kwargs)

        if segment_path is None:
            return None

        # Append to full path (avoid duplicating connection points)
        if len(full_path) == 0:
            full_path.append(segment_path)
        else:
            # Skip first point (already in previous segment)
            full_path.append(segment_path[1:])

    # Concatenate all segments
    return np.vstack(full_path)


def optimize_path(path: np.ndarray, env: Any, max_iterations: int = 100) -> np.ndarray:
    """
    Optimize path by shortcutting.

    Attempts to connect non-adjacent waypoints directly if collision-free.

    Args:
        path: Input path (N, 2)
        env: Environment
        max_iterations: Maximum shortcut attempts

    Returns:
        Optimized path
    """
    if path is None or len(path) <= 2:
        return path

    optimized = path.copy()

    for _ in range(max_iterations):
        if len(optimized) <= 2:
            break

        # Try random shortcut
        i = np.random.randint(0, len(optimized) - 2)
        j = np.random.randint(i + 2, len(optimized))

        # Check if direct connection is valid
        if check_line_collision(env, optimized[i], optimized[j]):
            # Remove intermediate points
            optimized = np.vstack([optimized[:i+1], optimized[j:]])

    return optimized


# Convenience interface matching other planners
def solve(env: Any, **kwargs) -> Optional[np.ndarray]:
    """
    Solve planning problem with RRT*.

    Args:
        env: Environment with AUDR-compatible interface
        **kwargs: Additional arguments for rrt_star()

    Returns:
        Path as (N, 2) array, or None if failed
    """
    path = rrt_star(env, **kwargs)

    if path is not None:
        # Optionally optimize
        path = optimize_path(path, env, max_iterations=50)

    return path


if __name__ == "__main__":
    print("RRT* Path Planner")
    print("=" * 70)

    # Create simple test environment
    class MockEnv:
        def __init__(self):
            self.start_pos = np.array([0.0, 0.0])
            self.goal_pos = np.array([10.0, 10.0])
            self.x_min, self.x_max = -1.0, 11.0
            self.y_min, self.y_max = -1.0, 11.0
            self.obstacles = [
                (0, 5.0, 5.0, 1.5),  # Circle at center
                (0, 3.0, 7.0, 0.8),
                (0, 7.0, 3.0, 0.8),
            ]

        def is_navigable(self, pos):
            pos = np.array(pos)

            # Check bounds
            if pos[0] < self.x_min or pos[0] > self.x_max:
                return False
            if pos[1] < self.y_min or pos[1] > self.y_max:
                return False

            # Check obstacles
            for obs_type, x, y, r in self.obstacles:
                if np.linalg.norm(pos - np.array([x, y])) < r:
                    return False

            return True

    # Test
    print("\nTest 1: Basic RRT*")
    env = MockEnv()

    path = solve(env, max_iterations=5000, step_size=0.5, rewire_radius=1.5)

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

        # Plot path
        plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='RRT* Path')
        plt.scatter(path[:, 0], path[:, 1], c='blue', s=30)

        # Plot start/goal
        plt.scatter(*env.start_pos, c='green', s=200, marker='o', label='Start', zorder=5)
        plt.scatter(*env.goal_pos, c='red', s=200, marker='*', label='Goal', zorder=5)

        plt.xlim(env.x_min, env.x_max)
        plt.ylim(env.y_min, env.y_max)
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('RRT* Path Planning')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

        output_path = "rrt_star_demo.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Visualization saved to: {output_path}")

    else:
        print(f"✗ Path not found")

    print("\n" + "=" * 70)
