"""
B1K Environment API

AUDR-compatible environment interface for B1K scenes.
Provides the same API as AUDR's env_0.ControlEnv but backed by B1K data.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Union
from pathlib import Path

from b1k_scene_config import B1KSceneConfig, load_b1k_scene, create_task_from_scene


class B1KPlanningEnv:
    """
    B1K environment for path planning tasks.

    Provides AUDR-compatible interface:
    - obstacles: List of (type, x, y, radius) tuples
    - x_min, x_max, y_min, y_max: Map boundaries
    - start_pos, goal_pos: Task specification
    - is_navigable(): Collision checking
    - evaluate(): Solution evaluation
    """

    def __init__(
        self,
        scene_config: B1KSceneConfig,
        start_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        task_type: int = 1,  # 1=path planning (AUDR convention)
        seed: Optional[int] = None
    ):
        """
        Args:
            scene_config: B1K scene configuration
            start_pos: (x, y) start position in meters
            goal_pos: (x, y) goal position in meters
            task_type: Task type (1=path planning, matching AUDR)
            seed: Random seed
        """
        self.scene_config = scene_config
        self.start_pos = np.array(start_pos, dtype=float)
        self.goal_pos = np.array(goal_pos, dtype=float)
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

        # For LLM prompts
        self.description = self._generate_description()

    def _generate_description(self) -> str:
        """
        Generate AUDR-style task description for LLM prompts.

        Returns:
            Task description string
        """
        desc = f"Try to solve the following path planning problem. "
        desc += f"You are at point ({self.start_pos[0]:.3f}, {self.start_pos[1]:.3f}). "
        desc += f"The goal is to reach the point ({self.goal_pos[0]:.3f}, {self.goal_pos[1]:.3f}) "
        desc += f"while avoiding obstacles (for both waypoints and paths) and keep the path in map range. "
        desc += f"\n\n"

        desc += f"The obstacles are in format List((type, x, y, radius)), with type=0 for circle and type=1 for square. "
        desc += f"For squares, side=sqrt(2)*radius. "
        desc += f"\n\n"

        # Format obstacles (limit to reasonable number for prompt)
        if len(self.obstacles) <= 20:
            obs_str = ",".join([f"({t},{x:.3f},{y:.3f},{r:.3f})" for t, x, y, r in self.obstacles])
            desc += f"The obstacles are {obs_str}. "
        else:
            # Too many obstacles - just mention the count
            desc += f"There are {len(self.obstacles)} obstacles. "

        desc += f"You can access the obstacles variable using `env.obstacles`. "
        desc += f"\n\n"

        desc += f"The trajectory cannot be outside of the map range: "
        desc += f"{self.x_min:.2f}<=x<={self.x_max:.2f}, {self.y_min:.2f}<=y<={self.y_max:.2f}. "

        return desc

    def get_env_api_description(self) -> str:
        """
        Get description of environment APIs for LLM prompts.

        Returns:
            API description string
        """
        desc = "env.obstacles (list of (type, x, y, radius) tuples), "
        desc += "env.start_pos (numpy array [x, y]), "
        desc += "env.goal_pos (numpy array [x, y]), "
        desc += "env.x_min, env.x_max, env.y_min, env.y_max (floats), "
        desc += "env.is_navigable(pos) (check if position is free), "
        desc += "env.check_path_collision(path) (check if path collides)"

        return desc

    def world_to_pixel(self, world_xy: np.ndarray) -> np.ndarray:
        """
        Convert world coordinates to pixel coordinates.

        Args:
            world_xy: (N, 2) array of (x, y) world coordinates

        Returns:
            (N, 2) array of (row, col) pixel coordinates
        """
        world_xy = np.atleast_2d(world_xy)
        height, width = self._binary_map.shape

        # Convert to pixel space
        pixel_xy = world_xy / self._map_resolution + np.array([width / 2.0, height / 2.0])

        # Flip y-axis
        pixel_coords = np.zeros_like(pixel_xy, dtype=int)
        pixel_coords[:, 0] = height - pixel_xy[:, 1].astype(int)  # row
        pixel_coords[:, 1] = pixel_xy[:, 0].astype(int)  # col

        return pixel_coords

    def is_navigable(self, pos: Union[Tuple[float, float], np.ndarray]) -> bool:
        """
        Check if a position is navigable (not in obstacle).

        Args:
            pos: (x, y) position in world coordinates

        Returns:
            True if navigable, False if in obstacle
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

        # Check pixel bounds
        height, width = self._binary_map.shape
        if row < 0 or row >= height or col < 0 or col >= width:
            return False

        # Check if free (255 = free, 0 = occupied)
        return self._binary_map[row, col] == 255

    def check_path_collision(
        self,
        path: np.ndarray,
        check_interval: float = 0.005
    ) -> bool:
        """
        Check if a path collides with obstacles.

        CRITICAL: Samples in WORLD SPACE, not pixel space!

        The world-to-pixel conversion uses truncation, so we cannot reliably check
        collision by drawing lines in pixel space. Instead, we sample the world-space
        line and let is_navigable() handle the coordinate conversion for each point.

        Args:
            path: (N, 2) array of waypoints
            check_interval: Sampling interval in meters (default: 0.005m = 0.5 pixels)

        Returns:
            True if path is collision-free, False if collision detected
        """
        if path is None or len(path) == 0:
            return False

        path = np.atleast_2d(path)

        # Check each waypoint
        for i in range(len(path)):
            if not self.is_navigable(path[i]):
                return False

        # Check segments between waypoints in WORLD SPACE
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i + 1]

            # Compute segment length in world coordinates
            segment_length = np.linalg.norm(p2 - p1)

            if segment_length > 0:
                # Number of interpolation points
                num_checks = int(np.ceil(segment_length / check_interval))

                # Interpolate and check in WORLD SPACE
                for j in range(1, num_checks):
                    t = j / num_checks
                    p_interp = (1 - t) * p1 + t * p2
                    if not self.is_navigable(p_interp):
                        return False

        return True

    def compute_path_length(self, path: np.ndarray) -> float:
        """
        Compute total path length.

        Args:
            path: (N, 2) array of waypoints

        Returns:
            Total path length in meters
        """
        if path is None or len(path) < 2:
            return 0.0

        path = np.atleast_2d(path)
        return np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))

    def evaluate(self, solution: Optional[np.ndarray]) -> Dict:
        """
        Evaluate a path planning solution.

        Args:
            solution: (N, 2) array of waypoints, or None if failed

        Returns:
            Dictionary with evaluation results:
            - success: bool
            - diagnose: str (error message if failed)
            - tracking_error: float (distance from goal)
            - trajs: path array
            - path_length: float
        """
        result = {
            'success': False,
            'diagnose': '',
            'tracking_error': None,
            'trajs': None,
            'path_length': None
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
            result['diagnose'] = "Solution must have at least 2 waypoints (start and goal)."
            return result

        # Check start position
        start_error = np.linalg.norm(solution[0] - self.start_pos)
        if start_error > 0.5:  # Allow 0.5m tolerance
            result['diagnose'] = f"Path does not start near start_pos. " \
                               f"First waypoint: {solution[0]}, expected: {self.start_pos}, " \
                               f"distance: {start_error:.3f}m"
            return result

        # Check goal position
        goal_error = np.linalg.norm(solution[-1] - self.goal_pos)
        result['tracking_error'] = goal_error

        if goal_error > 0.5:  # Allow 0.5m tolerance
            result['diagnose'] = f"Path does not reach goal_pos. " \
                               f"Last waypoint: {solution[-1]}, expected: {self.goal_pos}, " \
                               f"distance: {goal_error:.3f}m"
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

        # Success!
        result['success'] = True
        result['trajs'] = solution
        result['path_length'] = self.compute_path_length(solution)
        result['diagnose'] = f"Success! Path length: {result['path_length']:.2f}m"

        return result

    def visualization(self, path: Optional[np.ndarray] = None, figsize=(10, 10)):
        """
        Visualize the environment and path.

        Args:
            path: Optional (N, 2) array of waypoints to plot
            figsize: Figure size
        """
        plt.figure(figsize=figsize)

        # Plot traversability map
        # IMPORTANT: Use origin='upper' to match world_to_pixel coordinate system
        # world_to_pixel flips Y (row = height - pixel_y), so we need origin='upper'
        plt.imshow(
            self._binary_map,
            extent=[self.x_min, self.x_max, self.y_min, self.y_max],
            origin='upper',
            cmap='gray',
            alpha=0.6
        )

        # Plot obstacles
        for obs_type, x, y, r in self.obstacles:
            if obs_type == 0:  # Circle
                circle = plt.Circle((x, y), r, color='red', fill=False, linewidth=2)
                plt.gca().add_patch(circle)
            else:  # Square
                side = np.sqrt(2) * r
                rect = plt.Rectangle(
                    (x - side/2, y - side/2), side, side,
                    color='red', fill=False, linewidth=2
                )
                plt.gca().add_patch(rect)

        # Plot start and goal
        plt.plot(self.start_pos[0], self.start_pos[1], 'go', markersize=15, label='Start')
        plt.plot(self.goal_pos[0], self.goal_pos[1], 'r*', markersize=20, label='Goal')

        # Plot path
        if path is not None:
            path = np.atleast_2d(path)
            plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='Path')
            plt.plot(path[:, 0], path[:, 1], 'b.', markersize=8)

        plt.xlim(self.x_min, self.x_max)
        plt.ylim(self.y_min, self.y_max)
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title(f'{self.scene_config.scene_name} - Path Planning Task')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')


def create_b1k_planning_env(
    scene_dir: str,
    start_pos: Optional[Tuple[float, float]] = None,
    goal_pos: Optional[Tuple[float, float]] = None,
    goal_object_name: Optional[str] = None,
    random_start_goal: bool = False,
    floor: int = 0,
    seed: Optional[int] = None,
    **scene_kwargs
) -> B1KPlanningEnv:
    """
    Convenience function to create a B1K planning environment.

    Args:
        scene_dir: Path to B1K scene directory
        start_pos: Start position (x, y)
        goal_pos: Goal position (x, y)
        goal_object_name: Name of goal object (alternative to goal_pos)
        random_start_goal: Randomly sample start and goal
        floor: Floor number
        seed: Random seed
        **scene_kwargs: Additional arguments for load_b1k_scene()

    Returns:
        B1KPlanningEnv

    Example:
        >>> env = create_b1k_planning_env(
        ...     '/datasets/behavior-1k-assets/scenes/Beechwood_1_int',
        ...     start_pos=(0.0, 0.0),
        ...     goal_pos=(5.0, 5.0),
        ...     seed=42
        ... )
        >>> print(env.description)
    """
    # Load scene
    scene_config = load_b1k_scene(scene_dir, floor=floor, **scene_kwargs)

    # Create task
    task = create_task_from_scene(
        scene_config,
        start_pos=start_pos,
        goal_pos=goal_pos,
        goal_object_name=goal_object_name,
        random_start_goal=random_start_goal,
        seed=seed
    )

    # Create environment
    return B1KPlanningEnv(
        scene_config=scene_config,
        start_pos=task['start_pos'],
        goal_pos=task['goal_pos'],
        task_type=1,
        seed=seed
    )


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python b1k_env.py <path_to_scene_dir>")
        print("\nExample:")
        print("  python b1k_env.py /datasets/behavior-1k-assets/scenes/Beechwood_1_int")
        sys.exit(1)

    scene_dir = sys.argv[1]

    print(f"Creating environment from: {scene_dir}")

    # Create environment with random start/goal
    env = create_b1k_planning_env(
        scene_dir,
        random_start_goal=True,
        seed=42,
        include_object_obstacles=True,
        furniture_only=True
    )

    print(f"\n{'='*60}")
    print("ENVIRONMENT DESCRIPTION (for LLM prompt):")
    print(f"{'='*60}")
    print(env.description)
    print(f"{'='*60}\n")

    print(f"Environment API:")
    print(f"  {env.get_env_api_description()}")

    # Test collision checking
    print(f"\nTesting collision checking:")
    print(f"  Start position navigable: {env.is_navigable(env.start_pos)}")
    print(f"  Goal position navigable: {env.is_navigable(env.goal_pos)}")

    # Create a simple straight-line path (will likely collide)
    simple_path = np.array([env.start_pos, env.goal_pos])
    result = env.evaluate(simple_path)

    print(f"\nEvaluating straight-line path:")
    print(f"  Success: {result['success']}")
    print(f"  Diagnose: {result['diagnose']}")

    # Visualize
    print(f"\nGenerating visualization...")
    env.visualization(path=simple_path if not result['success'] else None)
    plt.savefig('/tmp/b1k_env_test.png', dpi=100, bbox_inches='tight')
    print(f"Saved to: /tmp/b1k_env_test.png")
    plt.close()

    print(f"\nEnvironment creation successful!")
