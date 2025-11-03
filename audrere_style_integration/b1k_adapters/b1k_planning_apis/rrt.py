"""
RRT (Rapidly-exploring Random Tree) planner for B1K.

Implements standard RRT sampling-based planning.
"""

import numpy as np
from typing import Tuple, List, Optional, Callable


class Node:
    """Node in the RRT tree"""
    def __init__(self, pos: np.ndarray):
        self.pos = np.array(pos, dtype=float)
        self.parent = None


def distance(pos1: np.ndarray, pos2: np.ndarray) -> float:
    """Euclidean distance between two positions"""
    return np.linalg.norm(pos1 - pos2)


def nearest_node(tree: List[Node], pos: np.ndarray) -> Node:
    """Find nearest node in tree to given position"""
    return min(tree, key=lambda node: distance(node.pos, pos))


def steer(from_pos: np.ndarray, to_pos: np.ndarray, step_size: float) -> np.ndarray:
    """Steer from from_pos toward to_pos with maximum step size"""
    direction = to_pos - from_pos
    dist = np.linalg.norm(direction)

    if dist <= step_size:
        return to_pos
    else:
        return from_pos + (direction / dist) * step_size


def is_collision_free(from_pos: np.ndarray, to_pos: np.ndarray, env, resolution: float = 0.005) -> bool:
    """
    Check if path from from_pos to to_pos is collision-free.

    CRITICAL: Samples in WORLD SPACE, not pixel space!

    Why: The world-to-pixel conversion uses truncation. A line between two pixel
    coordinates does NOT necessarily cover all pixels that the world-space line
    passes through due to truncation artifacts in the coordinate conversion.

    Solution: Sample the line in world space at fine intervals (0.005m = 0.5 pixels),
    then use env.is_navigable() which correctly handles world-to-pixel conversion
    for each sample point.

    Args:
        from_pos: Start position in world coordinates
        to_pos: End position in world coordinates
        env: Environment with is_navigable() method
        resolution: Sampling interval in world coordinates (default: 0.005m = 0.5 pixels)
                   Must be ≤ 0.5 × map_resolution to guarantee no pixels are missed

    Returns:
        True if collision-free, False otherwise
    """
    # Check endpoints first
    if not env.is_navigable(from_pos):
        return False
    if not env.is_navigable(to_pos):
        return False

    # Calculate distance in world space
    dist = np.linalg.norm(to_pos - from_pos)

    if dist == 0:
        return True

    # Sample at fine intervals in WORLD SPACE
    # Use 0.005m = 0.5 pixels to guarantee we check every pixel
    num_checks = int(np.ceil(dist / resolution))

    # Check intermediate points
    for i in range(1, num_checks):
        t = i / num_checks
        pos = (1 - t) * from_pos + t * to_pos

        if not env.is_navigable(pos):
            return False

    return True


def extract_path(goal_node: Node) -> np.ndarray:
    """
    Extract path from tree by backtracking from goal to root.

    Args:
        goal_node: Node connected to goal

    Returns:
        (N, 2) numpy array of waypoints
    """
    path = []
    node = goal_node

    while node is not None:
        path.append(node.pos)
        node = node.parent

    path.reverse()
    return np.array(path)


def solve_sequence(
    env,
    max_iterations: int = 5000,
    step_size: float = 0.05,
    goal_tolerance: float = 0.5,
    goal_bias: float = 0.1
) -> np.ndarray:
    """
    RRT pathfinding with world-space collision checking.

    Uses dense world-space sampling (0.005m = 0.5 pixels) to guarantee no wall
    can be missed, properly handling coordinate conversion artifacts.

    Args:
        env: B1KPlanningEnv instance with:
            - start_pos: (x, y) start position
            - goal_pos: (x, y) goal position
            - x_min, x_max, y_min, y_max: map bounds
            - is_navigable(pos): collision checking function
        max_iterations: Maximum number of sampling iterations
        step_size: Maximum step size for tree extension (default: 0.05m = 5cm)
                   Smaller steps create smoother paths.
                   5cm step = 5 pixels on 0.01m/pixel maps.
        goal_tolerance: Distance to goal for success
        goal_bias: Probability of sampling goal directly

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal
    """
    # Initialize tree with start
    start_node = Node(env.start_pos)
    tree = [start_node]

    # Map bounds
    x_min, x_max = env.x_min, env.x_max
    y_min, y_max = env.y_min, env.y_max

    for iteration in range(max_iterations):
        # Sample random point (with goal bias)
        if np.random.random() < goal_bias:
            random_pos = env.goal_pos
        else:
            random_pos = np.array([
                np.random.uniform(x_min, x_max),
                np.random.uniform(y_min, y_max)
            ])

        # Find nearest node
        near_node = nearest_node(tree, random_pos)

        # Steer toward random point
        new_pos = steer(near_node.pos, random_pos, step_size)

        # Check if path is collision-free
        if is_collision_free(near_node.pos, new_pos, env):
            # Add new node to tree
            new_node = Node(new_pos)
            new_node.parent = near_node
            tree.append(new_node)

            # Check if goal reached
            if distance(new_pos, env.goal_pos) <= goal_tolerance:
                # Verify edge to goal is collision-free
                if is_collision_free(new_pos, env.goal_pos, env):
                    # Create final node at exact goal position
                    goal_node = Node(env.goal_pos)
                    goal_node.parent = new_node
                    tree.append(goal_node)

                    # Extract and return path
                    return extract_path(goal_node)

    # No path found within iteration limit
    raise ValueError(f"RRT failed to find path within {max_iterations} iterations")


if __name__ == "__main__":
    print("RRT planner for B1K")
    print("Usage: solve_sequence(env)")
    print("Returns: (N, 2) numpy array of waypoints")
