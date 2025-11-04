#!/usr/bin/env python3
"""
Multi-Waypoint Environment for B1K Planning

Extends B1K planning environment to handle multiple waypoints in sequence.
Supports BDDL NL tasks with semantic waypoint sequences.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union

# Add B1K adapters to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "audrere_style_integration/b1k_adapters"))

try:
    from b1k_env import B1KPlanningEnv
    from b1k_scene_config import B1KSceneConfig, load_b1k_scene, create_task_from_scene
except ImportError:
    print("Warning: Could not import b1k_env. Make sure path is correct.")
    # Create minimal stubs for standalone development
    class B1KPlanningEnv:
        pass
    class B1KSceneConfig:
        pass


class MultiWaypointPlanningEnv:
    """
    Extended B1K environment for multi-waypoint path planning.

    Handles tasks with N waypoints that must be visited in sequence:
    start → waypoint_1 → waypoint_2 → ... → waypoint_N → goal

    Features:
    - Sequential waypoint visiting
    - Optional waypoint ordering constraints
    - Approach distance specification per waypoint
    - Full-path evaluation (across all segments)
    """

    def __init__(
        self,
        scene_config: B1KSceneConfig,
        start_pos: Tuple[float, float],
        waypoints: List[Tuple[float, float]],
        goal_pos: Tuple[float, float],
        waypoint_names: Optional[List[str]] = None,
        approach_distances: Optional[List[float]] = None,
        ordered: bool = True,
        task_type: int = 2,  # 2 = multi-waypoint task
        seed: Optional[int] = None
    ):
        """
        Args:
            scene_config: B1K scene configuration
            start_pos: (x, y) start position
            waypoints: List of (x, y) waypoint positions
            goal_pos: (x, y) goal position
            waypoint_names: Optional names for waypoints (for visualization)
            approach_distances: Optional list of required approach distances per waypoint
            ordered: If True, waypoints must be visited in order
            task_type: Task type (2 = multi-waypoint)
            seed: Random seed
        """
        self.scene_config = scene_config
        self.start_pos = np.array(start_pos, dtype=float)
        self.waypoints = [np.array(wp, dtype=float) for wp in waypoints]
        self.goal_pos = np.array(goal_pos, dtype=float)
        self.waypoint_names = waypoint_names or [f"WP{i+1}" for i in range(len(waypoints))]
        self.approach_distances = approach_distances or [0.5] * len(waypoints)
        self.ordered = ordered
        self.task_type = task_type
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)

        # AUDR-compatible properties
        self.obstacles = scene_config.obstacles_combined
        self.x_min = scene_config.x_min
        self.x_max = scene_config.x_max
        self.y_min = scene_config.y_min
        self.y_max = scene_config.y_max

        # Internal state
        self._binary_map = scene_config.binary_map
        self._map_resolution = scene_config.map_resolution

        # Create sub-environments for each segment
        self.segment_envs = self._create_segment_environments()

        # For LLM prompts
        self.description = self._generate_description()

    def _create_segment_environments(self) -> List[B1KPlanningEnv]:
        """
        Create B1K environments for each segment.

        Segments: start→wp1, wp1→wp2, ..., wpN→goal

        Returns:
            List of B1KPlanningEnv instances
        """
        segments = []

        # Build full sequence: start → waypoints → goal
        full_sequence = [self.start_pos] + self.waypoints + [self.goal_pos]

        # Create environment for each segment
        for i in range(len(full_sequence) - 1):
            seg_env = B1KPlanningEnv(
                scene_config=self.scene_config,
                start_pos=tuple(full_sequence[i]),
                goal_pos=tuple(full_sequence[i + 1]),
                task_type=1,  # Standard path planning for each segment
                seed=self.seed
            )
            segments.append(seg_env)

        return segments

    def _generate_description(self) -> str:
        """
        Generate task description for LLM prompts.

        Returns:
            Multi-waypoint task description
        """
        desc = "Multi-waypoint path planning problem. "
        desc += f"Start at ({self.start_pos[0]:.3f}, {self.start_pos[1]:.3f}). "

        if self.ordered:
            desc += "Visit the following waypoints IN ORDER:\n"
        else:
            desc += "Visit the following waypoints (any order):\n"

        for i, (wp, name, dist) in enumerate(zip(self.waypoints, self.waypoint_names, self.approach_distances)):
            desc += f"  {i+1}. {name}: ({wp[0]:.3f}, {wp[1]:.3f}) [approach within {dist:.2f}m]\n"

        desc += f"Finally, reach the goal at ({self.goal_pos[0]:.3f}, {self.goal_pos[1]:.3f}).\n\n"

        desc += "Constraints:\n"
        desc += "- Avoid all obstacles\n"
        desc += f"- Stay within map bounds: {self.x_min:.2f}≤x≤{self.x_max:.2f}, {self.y_min:.2f}≤y≤{self.y_max:.2f}\n"
        desc += f"- Total waypoints: {len(self.waypoints)}\n"

        return desc

    def get_env_api_description(self) -> str:
        """Get description of environment APIs for LLM"""
        desc = "env.obstacles (list of (type, x, y, radius) tuples), "
        desc += "env.start_pos (numpy array [x, y]), "
        desc += "env.waypoints (list of numpy arrays [x, y]), "
        desc += "env.goal_pos (numpy array [x, y]), "
        desc += "env.waypoint_names (list of strings), "
        desc += "env.x_min, env.x_max, env.y_min, env.y_max (floats), "
        desc += "env.is_navigable(pos) (check if position is free), "
        desc += "env.check_path_collision(path) (check if path collides)"
        return desc

    def world_to_pixel(self, world_xy: np.ndarray) -> np.ndarray:
        """Convert world coordinates to pixel coordinates"""
        world_xy = np.atleast_2d(world_xy)
        height, width = self._binary_map.shape

        pixel_xy = world_xy / self._map_resolution + np.array([width / 2.0, height / 2.0])

        pixel_coords = np.zeros_like(pixel_xy, dtype=int)
        pixel_coords[:, 0] = height - pixel_xy[:, 1].astype(int)
        pixel_coords[:, 1] = pixel_xy[:, 0].astype(int)

        return pixel_coords

    def is_navigable(self, pos: Union[Tuple[float, float], np.ndarray]) -> bool:
        """
        Check if a position is navigable.

        Args:
            pos: (x, y) position

        Returns:
            True if navigable, False otherwise
        """
        pos = np.array(pos, dtype=float)

        # Check bounds
        if pos[0] < self.x_min or pos[0] > self.x_max:
            return False
        if pos[1] < self.y_min or pos[1] > self.y_max:
            return False

        # Check traversability map
        pixel = self.world_to_pixel(pos.reshape(1, 2))[0]
        row, col = pixel

        height, width = self._binary_map.shape
        if row < 0 or row >= height or col < 0 or col >= width:
            return False

        return self._binary_map[row, col] == 255

    def check_path_collision(self, path: np.ndarray, check_interval: float = 0.005) -> bool:
        """
        Check if a path collides with obstacles.

        Args:
            path: (N, 2) array of waypoints
            check_interval: Sampling interval in meters

        Returns:
            True if collision-free, False if collision
        """
        if path is None or len(path) == 0:
            return False

        path = np.atleast_2d(path)

        # Check each waypoint
        for i in range(len(path)):
            if not self.is_navigable(path[i]):
                return False

        # Check segments
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i + 1]

            segment_length = np.linalg.norm(p2 - p1)

            if segment_length > 0:
                num_checks = int(np.ceil(segment_length / check_interval))

                for j in range(1, num_checks):
                    t = j / num_checks
                    p_interp = (1 - t) * p1 + t * p2
                    if not self.is_navigable(p_interp):
                        return False

        return True

    def compute_path_length(self, path: np.ndarray) -> float:
        """Compute total path length"""
        if path is None or len(path) < 2:
            return 0.0

        path = np.atleast_2d(path)
        return np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))

    def check_waypoint_visited(
        self,
        path: np.ndarray,
        waypoint: np.ndarray,
        approach_distance: float
    ) -> Tuple[bool, float]:
        """
        Check if path visits a waypoint within approach distance.

        Args:
            path: (N, 2) path array
            waypoint: (2,) waypoint position
            approach_distance: Required approach distance

        Returns:
            (visited, min_distance)
        """
        if path is None or len(path) == 0:
            return False, float('inf')

        path = np.atleast_2d(path)
        waypoint = np.array(waypoint, dtype=float)

        # Compute distances from all path points to waypoint
        distances = np.linalg.norm(path - waypoint, axis=1)
        min_distance = np.min(distances)

        visited = min_distance <= approach_distance

        return visited, min_distance

    def evaluate(self, solution: Optional[np.ndarray]) -> Dict:
        """
        Evaluate a multi-waypoint path planning solution.

        Args:
            solution: (N, 2) array of waypoints forming complete path

        Returns:
            Dictionary with evaluation results
        """
        result = {
            'success': False,
            'diagnose': '',
            'tracking_error': None,
            'trajs': None,
            'path_length': None,
            'waypoints_visited': [],
            'waypoint_distances': []
        }

        # Check if solution exists
        if solution is None:
            result['diagnose'] = "No solution provided (returned None)."
            return result

        # Convert to numpy array
        try:
            solution = np.array(solution, dtype=float)
            if solution.ndim == 1:
                solution = solution.reshape(-1, 2)
        except Exception as e:
            result['diagnose'] = f"Invalid solution format: {e}"
            return result

        # Check dimensions
        if solution.shape[1] != 2:
            result['diagnose'] = f"Solution must be (N, 2) array, got shape {solution.shape}"
            return result

        if len(solution) < 2:
            result['diagnose'] = "Solution must have at least 2 waypoints."
            return result

        # Check start position
        start_error = np.linalg.norm(solution[0] - self.start_pos)
        if start_error > 0.5:
            result['diagnose'] = f"Path does not start near start_pos. Distance: {start_error:.3f}m"
            return result

        # Check goal position
        goal_error = np.linalg.norm(solution[-1] - self.goal_pos)
        result['tracking_error'] = goal_error

        if goal_error > 0.5:
            result['diagnose'] = f"Path does not reach goal_pos. Distance: {goal_error:.3f}m"
            return result

        # Check bounds
        if np.any(solution[:, 0] < self.x_min) or np.any(solution[:, 0] > self.x_max):
            result['diagnose'] = "Path goes outside x bounds."
            return result

        if np.any(solution[:, 1] < self.y_min) or np.any(solution[:, 1] > self.y_max):
            result['diagnose'] = "Path goes outside y bounds."
            return result

        # Check collisions
        if not self.check_path_collision(solution):
            result['diagnose'] = "Path collides with obstacles or occupied regions."
            return result

        # Check waypoint visiting
        for i, (wp, name, dist) in enumerate(zip(self.waypoints, self.waypoint_names, self.approach_distances)):
            visited, min_dist = self.check_waypoint_visited(solution, wp, dist)
            result['waypoints_visited'].append(visited)
            result['waypoint_distances'].append(min_dist)

            if not visited:
                result['diagnose'] = f"Waypoint {i+1} ({name}) not visited. " \
                                   f"Closest approach: {min_dist:.3f}m, required: {dist:.3f}m"
                return result

        # Success!
        result['success'] = True
        result['trajs'] = solution
        result['path_length'] = self.compute_path_length(solution)
        result['diagnose'] = f"Success! Path length: {result['path_length']:.2f}m, " \
                            f"visited {len(self.waypoints)} waypoints"

        return result

    def visualization(self, path: Optional[np.ndarray] = None, figsize=(12, 10)):
        """
        Visualize the multi-waypoint environment and path.

        Args:
            path: Optional (N, 2) array of waypoints to plot
            figsize: Figure size
        """
        plt.figure(figsize=figsize)

        # Plot traversability map
        plt.imshow(
            self._binary_map,
            extent=[self.x_min, self.x_max, self.y_min, self.y_max],
            origin='upper',
            cmap='gray',
            alpha=0.6
        )

        # Plot obstacles
        for obs_type, x, y, r in self.obstacles[:50]:  # Limit for visualization
            if obs_type == 0:  # Circle
                circle = plt.Circle((x, y), r, color='red', fill=False, linewidth=1, alpha=0.5)
                plt.gca().add_patch(circle)
            else:  # Square
                side = r * np.sqrt(2)
                square = plt.Rectangle((x - side/2, y - side/2), side, side,
                                      color='red', fill=False, linewidth=1, alpha=0.5)
                plt.gca().add_patch(square)

        # Plot start (green)
        plt.scatter(self.start_pos[0], self.start_pos[1],
                   c='green', s=200, marker='o', label='Start', zorder=5, edgecolors='black')

        # Plot waypoints (blue)
        for i, (wp, name, dist) in enumerate(zip(self.waypoints, self.waypoint_names, self.approach_distances)):
            plt.scatter(wp[0], wp[1], c='blue', s=150, marker='s', zorder=5, edgecolors='black')
            plt.text(wp[0] + 0.3, wp[1] + 0.3, f"{i+1}. {name}", fontsize=9, color='blue')

            # Draw approach radius
            approach_circle = plt.Circle((wp[0], wp[1]), dist, color='blue',
                                        fill=False, linewidth=1, linestyle='--', alpha=0.4)
            plt.gca().add_patch(approach_circle)

        # Plot goal (red)
        plt.scatter(self.goal_pos[0], self.goal_pos[1],
                   c='red', s=200, marker='*', label='Goal', zorder=5, edgecolors='black')

        # Plot path
        if path is not None:
            path = np.atleast_2d(path)
            plt.plot(path[:, 0], path[:, 1], 'purple', linewidth=2, label='Path', zorder=4)
            plt.scatter(path[:, 0], path[:, 1], c='purple', s=20, zorder=4, alpha=0.5)

        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title(f'Multi-Waypoint Task: {len(self.waypoints)} waypoints')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')


# Convenience functions
def create_multi_waypoint_env(
    scene_dir: str,
    start_pos: Tuple[float, float],
    waypoints: List[Tuple[float, float]],
    goal_pos: Tuple[float, float],
    **kwargs
) -> MultiWaypointPlanningEnv:
    """
    Create a multi-waypoint planning environment.

    Args:
        scene_dir: Path to B1K scene directory
        start_pos: (x, y) start position
        waypoints: List of (x, y) waypoint positions
        goal_pos: (x, y) goal position
        **kwargs: Additional arguments for MultiWaypointPlanningEnv

    Returns:
        MultiWaypointPlanningEnv instance
    """
    # Load scene
    scene_config = load_b1k_scene(scene_dir)

    # Create environment
    return MultiWaypointPlanningEnv(
        scene_config=scene_config,
        start_pos=start_pos,
        waypoints=waypoints,
        goal_pos=goal_pos,
        **kwargs
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-Waypoint Environment Demo")
    parser.add_argument(
        "scene_dir",
        type=str,
        nargs='?',
        default="/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int",
        help="Path to B1K scene directory"
    )

    args = parser.parse_args()

    print("="*70)
    print("MULTI-WAYPOINT ENVIRONMENT DEMO")
    print("="*70)

    # Create demo environment
    print(f"\nLoading scene: {args.scene_dir}")

    start = (0.0, 0.0)
    waypoints = [(2.0, 2.0), (4.0, 1.0), (3.0, -2.0)]
    goal = (5.0, -3.0)

    try:
        env = create_multi_waypoint_env(
            scene_dir=args.scene_dir,
            start_pos=start,
            waypoints=waypoints,
            goal_pos=goal,
            waypoint_names=["Kitchen", "Refrigerator", "Table"],
            approach_distances=[0.5, 0.3, 0.4]
        )

        print("\n✓ Environment created successfully!")
        print(f"\nTask:")
        print(f"  Start: {env.start_pos}")
        print(f"  Waypoints: {len(env.waypoints)}")
        for i, (wp, name) in enumerate(zip(env.waypoints, env.waypoint_names)):
            print(f"    {i+1}. {name}: {wp}")
        print(f"  Goal: {env.goal_pos}")

        print(f"\nDescription:")
        print(env.description)

        # Visualize
        print("\nGenerating visualization...")
        env.visualization()
        output_path = "multi_waypoint_demo.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to: {output_path}")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*70)
