#!/usr/bin/env python3
"""
A* Pathfinding for Navigation Verification

Uses proper A* algorithm instead of limited BFS to verify connectivity.
"""

import numpy as np
import heapq
from typing import Tuple, List, Optional


class AStarPathfinder:
    """A* pathfinding on binary map."""

    def __init__(self, binary_map: np.ndarray, map_resolution: float):
        """
        Initialize pathfinder.

        Args:
            binary_map: 2D binary map (255=navigable, 0=obstacle)
            map_resolution: Meters per pixel
        """
        self.binary_map = binary_map
        self.map_resolution = map_resolution
        self.height, self.width = binary_map.shape

    def world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to pixel coordinates."""
        pixel_x = int(x / self.map_resolution + self.width / 2)
        pixel_y = int(self.height / 2 - y / self.map_resolution)
        return pixel_y, pixel_x  # row, col

    def heuristic(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """Euclidean distance heuristic."""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def find_path(
        self,
        start_world: Tuple[float, float],
        goal_world: Tuple[float, float],
        timeout_iterations: int = 1000000
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Find path using A* algorithm.

        Args:
            start_world: Start position in world coordinates (x, y)
            goal_world: Goal position in world coordinates (x, y)
            timeout_iterations: Max iterations before timeout

        Returns:
            List of (row, col) positions forming path, or None if no path exists
        """
        start_row, start_col = self.world_to_pixel(*start_world)
        goal_row, goal_col = self.world_to_pixel(*goal_world)

        # Validate start and goal are in bounds and navigable
        if not (0 <= start_row < self.height and 0 <= start_col < self.width):
            print(f"Start out of bounds: ({start_row}, {start_col})")
            return None
        if not (0 <= goal_row < self.height and 0 <= goal_col < self.width):
            print(f"Goal out of bounds: ({goal_row}, {goal_col})")
            return None

        if self.binary_map[start_row, start_col] != 255:
            print(f"Start in obstacle: ({start_row}, {start_col}) = {self.binary_map[start_row, start_col]}")
            return None
        if self.binary_map[goal_row, goal_col] != 255:
            print(f"Goal in obstacle: ({goal_row}, {goal_col}) = {self.binary_map[goal_row, goal_col]}")
            return None

        # A* algorithm
        open_set = []
        heapq.heappush(open_set, (0, (start_row, start_col)))

        came_from = {}
        g_score = {(start_row, start_col): 0}
        f_score = {(start_row, start_col): self.heuristic((start_row, start_col), (goal_row, goal_col))}

        closed_set = set()
        iterations = 0

        while open_set and iterations < timeout_iterations:
            iterations += 1

            _, current = heapq.heappop(open_set)

            if current in closed_set:
                continue

            # Check if we reached goal (within tolerance)
            if abs(current[0] - goal_row) <= 2 and abs(current[1] - goal_col) <= 2:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                print(f"✓ Path found in {iterations} iterations, length: {len(path)}")
                return path

            closed_set.add(current)

            # 8-connected neighbors
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
                neighbor = (current[0] + dr, current[1] + dc)

                if neighbor in closed_set:
                    continue

                # Check bounds
                if not (0 <= neighbor[0] < self.height and 0 <= neighbor[1] < self.width):
                    continue

                # Check navigability
                if self.binary_map[neighbor[0], neighbor[1]] != 255:
                    continue

                # Calculate tentative g_score
                move_cost = 1.414 if abs(dr) + abs(dc) == 2 else 1.0  # Diagonal vs straight
                tentative_g = g_score[current] + move_cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, (goal_row, goal_col))
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, neighbor))

        print(f"✗ No path found after {iterations} iterations")
        return None

    def check_connectivity(
        self,
        positions: List[Tuple[float, float]]
    ) -> Tuple[bool, str, List[Optional[List[Tuple[int, int]]]]]:
        """
        Check if all consecutive waypoints are connected.

        Args:
            positions: List of (x, y) positions in world coordinates

        Returns:
            (is_connected, message, paths) where paths is list of paths between waypoints
        """
        if len(positions) < 2:
            return True, "Only one waypoint", []

        paths = []

        for i in range(len(positions) - 1):
            start = positions[i]
            goal = positions[i + 1]

            path = self.find_path(start, goal)
            paths.append(path)

            if path is None:
                return False, (
                    f"Waypoints {i} and {i+1} are DISCONNECTED via A*. "
                    f"No path exists between ({start[0]:.2f}, {start[1]:.2f}) and ({goal[0]:.2f}, {goal[1]:.2f})."
                ), paths

        return True, "All waypoints are connected via A*", paths


if __name__ == "__main__":
    from pathlib import Path
    from custom_scene_adapter import load_custom_scene
    from custom_semantic_mapper import CustomSemanticMapper

    print("="*70)
    print("A* PATHFINDING TEST")
    print("="*70)

    # Load scene
    nov3_dir = Path(__file__).parent
    scene_config = load_custom_scene(str(nov3_dir))
    mapper = CustomSemanticMapper(scene_config)

    # Create pathfinder
    pathfinder = AStarPathfinder(scene_config.binary_map, scene_config.map_resolution)

    # Test Task 1 waypoints
    task1_waypoints = ['refrigerator', 'kitchen', 'coffee_table', 'living_room']

    print("\nTask 1 Waypoints:")
    positions = []
    for name in task1_waypoints:
        loc = mapper.get_location(name)
        if loc:
            positions.append((loc.position_2d[0], loc.position_2d[1]))
            print(f"  {name:20s} → ({loc.position_2d[0]:7.2f}, {loc.position_2d[1]:7.2f})")

    print("\nTesting A* Connectivity:")
    print("="*70)

    is_connected, message, paths = pathfinder.check_connectivity(positions)

    print(f"\nResult: {message}")

    if is_connected:
        print("\n✓ All waypoints are connected!")
        for i, path in enumerate(paths):
            if path:
                print(f"  Path {i} → {i+1}: {len(path)} steps")
    else:
        print("\n✗ Connectivity failed")

    print("\n" + "="*70)
