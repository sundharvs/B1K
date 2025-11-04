"""
A* grid-based path planner for B1K.

Implements standard A* search on the 2D occupancy grid.
"""

import numpy as np
import heapq
from typing import Tuple, List, Optional, Callable


class Node:
    """Node for A* search"""
    def __init__(self, pos: Tuple[int, int], g: float = 0.0, h: float = 0.0, parent=None):
        self.pos = pos
        self.g = g  # Cost from start
        self.h = h  # Heuristic to goal
        self.f = g + h  # Total cost
        self.parent = parent

    def __lt__(self, other):
        return self.f < other.f


def euclidean_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
    """Euclidean distance heuristic"""
    return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)


def is_collision_free(from_pos: np.ndarray, to_pos: np.ndarray, env, resolution: float = 0.005) -> bool:
    """
    Check if path from from_pos to to_pos is collision-free.

    Args:
        from_pos: Start position in world coordinates
        to_pos: End position in world coordinates
        env: Environment with is_navigable() method
        resolution: Sampling interval in world coordinates (default: 0.005m)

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
    num_checks = int(np.ceil(dist / resolution))

    # Check intermediate points
    for i in range(1, num_checks):
        t = i / num_checks
        pos = (1 - t) * from_pos + t * to_pos

        if not env.is_navigable(pos):
            return False

    return True


def simplify_path(path: np.ndarray, env, resolution: float = 0.005) -> np.ndarray:
    """
    Simplify path by removing unnecessary waypoints using shortcut method.

    Args:
        path: (N, 2) numpy array of waypoints
        env: Environment with is_navigable() method
        resolution: Collision checking resolution (default: 0.005m)

    Returns:
        (M, 2) simplified path with M <= N waypoints
    """
    if len(path) <= 2:
        return path

    simplified = [path[0]]  # Always keep start
    current_idx = 0

    while current_idx < len(path) - 1:
        # Try to connect to furthest possible waypoint
        furthest_idx = current_idx + 1

        for next_idx in range(len(path) - 1, current_idx, -1):
            if is_collision_free(path[current_idx], path[next_idx], env, resolution):
                furthest_idx = next_idx
                break

        # Add the furthest reachable waypoint
        if furthest_idx < len(path):
            simplified.append(path[furthest_idx])
            current_idx = furthest_idx
        else:
            break

    return np.array(simplified)


def solve_sequence(env, start=None, goal=None, simplify: bool = True) -> np.ndarray:
    """
    A* pathfinding on the environment's binary map.

    Args:
        env: PlanningEnv instance with:
            - start_pos: (x, y) in world coordinates (or pass as parameter)
            - goal_pos: (x, y) in world coordinates (or pass as parameter)
            - _binary_map OR binary_map: (H, W) array, 0=occupied, 255=free
            - world_to_pixel: conversion function (optional)
        start: Optional (x, y) start position (overrides env.start_pos)
        goal: Optional (x, y) goal position (overrides env.goal_pos)
        simplify: Whether to apply path simplification (default: True)
                  Removes unnecessary waypoints for more direct paths.

    Returns:
        path: (N, 2) numpy array of waypoints in world coordinates
    """
    # Handle start/goal parameters
    if start is not None:
        env.start_pos = np.array(start, dtype=float)
    if goal is not None:
        env.goal_pos = np.array(goal, dtype=float)
    # Get map data
    binary_map = env._binary_map
    height, width = binary_map.shape

    # Convert start and goal to pixel coordinates
    # world_to_pixel returns (pixel_x, pixel_y), but we need (row, col) for array indexing
    start_pixel_xy = env.world_to_pixel(env.start_pos.reshape(1, 2))[0]
    goal_pixel_xy = env.world_to_pixel(env.goal_pos.reshape(1, 2))[0]

    # Convert to (row, col) format: row=pixel_y, col=pixel_x
    start_pixel = (int(start_pixel_xy[1]), int(start_pixel_xy[0]))
    goal_pixel = (int(goal_pixel_xy[1]), int(goal_pixel_xy[0]))

    # Check bounds (row < height, col < width)
    if not (0 <= start_pixel[0] < height and 0 <= start_pixel[1] < width):
        raise ValueError(f"Start position out of bounds: {start_pixel}")

    if not (0 <= goal_pixel[0] < height and 0 <= goal_pixel[1] < width):
        raise ValueError(f"Goal position out of bounds: {goal_pixel}")

    # Check if start and goal are free (using [row, col] indexing)
    if binary_map[start_pixel[0], start_pixel[1]] == 0:
        raise ValueError(f"Start position is in obstacle: {start_pixel}")

    if binary_map[goal_pixel[0], goal_pixel[1]] == 0:
        raise ValueError(f"Goal position is in obstacle: {goal_pixel}")

    # A* search
    start_node = Node(start_pixel, g=0, h=euclidean_distance(start_pixel, goal_pixel))
    open_set = [start_node]
    closed_set = set()
    node_dict = {start_pixel: start_node}

    # 8-connected neighbors
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    # Costs for diagonal and straight moves
    straight_cost = 1.0
    diagonal_cost = np.sqrt(2)

    while open_set:
        # Get node with minimum f
        current = heapq.heappop(open_set)

        # Check if goal reached
        if current.pos == goal_pixel:
            # Reconstruct path
            path_pixels = []
            node = current
            while node is not None:
                path_pixels.append(node.pos)
                node = node.parent

            path_pixels.reverse()

            # Convert to world coordinates using reverse of world_to_pixel
            path_world = []
            for row, col in path_pixels:
                # Reverse of world_to_pixel conversion
                # pixel_x = world_x / resolution + width / 2  =>  world_x = (pixel_x - width/2) * resolution
                # pixel_y = height / 2 - world_y / resolution  =>  world_y = (height/2 - pixel_y) * resolution
                pixel_x = col
                pixel_y = row
                world_x = (pixel_x - width / 2.0) * env.map_resolution
                world_y = (height / 2.0 - pixel_y) * env.map_resolution
                path_world.append([world_x, world_y])

            path = np.array(path_world)

            # Apply simplification if requested
            if simplify:
                path = simplify_path(path, env)

            return path

        # Mark as visited
        closed_set.add(current.pos)

        # Explore neighbors
        for dr, dc in neighbors:
            neighbor_pos = (current.pos[0] + dr, current.pos[1] + dc)

            # Check bounds
            if not (0 <= neighbor_pos[0] < height and 0 <= neighbor_pos[1] < width):
                continue

            # Check if already visited
            if neighbor_pos in closed_set:
                continue

            # Check if free (neighbor_pos is already in (row, col) format)
            if binary_map[neighbor_pos[0], neighbor_pos[1]] == 0:
                continue

            # Compute cost
            if dr == 0 or dc == 0:
                move_cost = straight_cost
            else:
                move_cost = diagonal_cost

            tentative_g = current.g + move_cost

            # Check if this path is better
            if neighbor_pos in node_dict:
                neighbor_node = node_dict[neighbor_pos]
                if tentative_g < neighbor_node.g:
                    # Update node
                    neighbor_node.g = tentative_g
                    neighbor_node.f = neighbor_node.g + neighbor_node.h
                    neighbor_node.parent = current
                    # Re-add to open set (will be sorted)
                    heapq.heappush(open_set, neighbor_node)
            else:
                # Create new node
                neighbor_node = Node(
                    neighbor_pos,
                    g=tentative_g,
                    h=euclidean_distance(neighbor_pos, goal_pixel),
                    parent=current
                )
                node_dict[neighbor_pos] = neighbor_node
                heapq.heappush(open_set, neighbor_node)

    # No path found
    raise ValueError("No path found from start to goal")


if __name__ == "__main__":
    print("A* planner for B1K")
    print("Usage: solve_sequence(env)")
    print("Returns: (N, 2) numpy array of waypoints")
