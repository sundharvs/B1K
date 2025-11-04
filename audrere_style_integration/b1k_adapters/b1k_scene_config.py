"""
B1K Scene Configuration

Combines traversability map and object data into a unified scene representation.
Provides complete scene information for path planning tasks.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from pathlib import Path

from b1k_map_parser import B1KMapParser, MapInfo, parse_b1k_map
from b1k_object_parser import B1KObjectParser, SceneObjectData, parse_b1k_objects


@dataclass
class B1KSceneConfig:
    """
    Unified scene configuration combining map and object data.

    This provides all information needed for AUDR-style path planning:
    - Map bounds
    - Combined obstacles (from map + objects)
    - Object positions (for goal selection)
    - Binary traversability map (for collision checking)
    """
    scene_name: str

    # Map information
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    map_resolution: float
    binary_map: np.ndarray

    # Obstacles
    obstacles_from_map: List[Tuple[int, float, float, float]]  # AUDR format
    obstacles_from_objects: List[Tuple[int, float, float, float]]  # AUDR format
    obstacles_combined: List[Tuple[int, float, float, float]]  # All obstacles

    # Object data
    object_data: SceneObjectData

    # Metadata
    map_info: MapInfo


class B1KSceneConfigBuilder:
    """
    Builder class for creating B1K scene configurations.

    This combines map and object parsing into a single convenient interface.
    """

    def __init__(
        self,
        map_resolution: float = 0.01,
        obstacle_extraction_method: str = 'circles'
    ):
        """
        Args:
            map_resolution: Meters per pixel for map parsing
            obstacle_extraction_method: 'circles' or 'grid'
        """
        self.map_parser = B1KMapParser(map_resolution=map_resolution)
        self.object_parser = B1KObjectParser()
        self.obstacle_extraction_method = obstacle_extraction_method

    def build_from_paths(
        self,
        scene_name: str,
        map_path: str,
        json_path: str,
        include_map_obstacles: bool = True,
        include_object_obstacles: bool = True,
        furniture_only: bool = True,
        **map_kwargs
    ) -> B1KSceneConfig:
        """
        Build scene configuration from file paths.

        Args:
            scene_name: Name of the scene
            map_path: Path to traversability map PNG
            json_path: Path to scene JSON file
            include_map_obstacles: Whether to extract obstacles from map
            include_object_obstacles: Whether to include objects as obstacles
            furniture_only: If True, only include furniture objects as obstacles
            **map_kwargs: Additional arguments for map parsing

        Returns:
            B1KSceneConfig
        """
        # Parse map
        map_info = self.map_parser.parse_map(
            map_path,
            obstacle_extraction_method=self.obstacle_extraction_method,
            **map_kwargs
        )

        # Parse objects
        filter_categories = None
        if include_object_obstacles and furniture_only:
            filter_categories = [
                'chair', 'armchair', 'table', 'desk', 'sofa', 'bed',
                'shelf', 'cabinet', 'bookshelf', 'counter', 'stool'
            ]

        object_data = self.object_parser.parse_objects(
            json_path,
            filter_categories=filter_categories
        )

        # Prepare obstacles
        obstacles_from_map = []
        obstacles_from_objects = []

        if include_map_obstacles:
            obstacles_from_map = map_info.obstacles_audr_format

        if include_object_obstacles:
            obstacles_from_objects = self.object_parser.convert_objects_to_obstacles(
                object_data
            )

        # Combine obstacles
        obstacles_combined = obstacles_from_map + obstacles_from_objects

        # Create configuration
        return B1KSceneConfig(
            scene_name=scene_name,
            x_min=map_info.x_min,
            x_max=map_info.x_max,
            y_min=map_info.y_min,
            y_max=map_info.y_max,
            map_resolution=map_info.resolution,
            binary_map=map_info.binary_map,
            obstacles_from_map=obstacles_from_map,
            obstacles_from_objects=obstacles_from_objects,
            obstacles_combined=obstacles_combined,
            object_data=object_data,
            map_info=map_info
        )

    def build_from_scene_dir(
        self,
        scene_dir: str,
        floor: int = 0,
        use_no_obj_map: bool = False,
        use_no_door_map: bool = True,  # NEW: Use open doors by default
        **kwargs
    ) -> B1KSceneConfig:
        """
        Build scene configuration from B1K scene directory.

        Automatically locates map and JSON files based on standard B1K structure.

        Args:
            scene_dir: Path to scene directory (e.g., 'datasets/.../scenes/Beechwood_1_int/')
            floor: Floor number (default: 0)
            use_no_obj_map: If True, use floor_trav_no_obj map (obstacles from structure only)
            use_no_door_map: If True, use floor_trav_no_door map (doors are open, passable)
            **kwargs: Additional arguments for build_from_paths()

        Returns:
            B1KSceneConfig
        """
        scene_path = Path(scene_dir)
        scene_name = scene_path.name

        # Locate map file - prioritize no_door version for navigation
        if use_no_obj_map:
            map_filename = f'floor_trav_no_obj_{floor}.png'
        elif use_no_door_map:
            # Use no_door variant so doorways are passable
            map_filename = f'floor_trav_no_door_{floor}.png'
        else:
            map_filename = f'floor_trav_{floor}.png'

        map_path = scene_path / 'layout' / map_filename

        # Locate JSON file
        json_path = scene_path / 'json' / f'{scene_name}_best.json'

        if not map_path.exists():
            raise FileNotFoundError(f"Map not found: {map_path}")

        if not json_path.exists():
            raise FileNotFoundError(f"JSON not found: {json_path}")

        return self.build_from_paths(
            scene_name=scene_name,
            map_path=str(map_path),
            json_path=str(json_path),
            **kwargs
        )


# Convenience functions
def load_b1k_scene(
    scene_dir: str,
    floor: int = 0,
    map_resolution: float = 0.01,
    obstacle_method: str = 'circles',
    include_map_obstacles: bool = False,
    include_object_obstacles: bool = True,
    use_no_door_map: bool = True,  # NEW: Default to open doors
    **kwargs
) -> B1KSceneConfig:
    """
    Convenience function to load a B1K scene.

    Args:
        scene_dir: Path to scene directory
        floor: Floor number
        map_resolution: Meters per pixel
        obstacle_method: 'circles' or 'grid'
        include_map_obstacles: Extract obstacles from traversability map
        include_object_obstacles: Include scene objects as obstacles
        use_no_door_map: If True, use map with open doors (recommended for navigation)
        **kwargs: Additional arguments

    Returns:
        B1KSceneConfig

    Example:
        >>> scene = load_b1k_scene(
        ...     '/datasets/behavior-1k-assets/scenes/Beechwood_1_int',
        ...     floor=0,
        ...     include_object_obstacles=True
        ... )
        >>> print(f"Map bounds: [{scene.x_min:.1f}, {scene.x_max:.1f}] x "
        ...       f"[{scene.y_min:.1f}, {scene.y_max:.1f}]")
        >>> print(f"Total obstacles: {len(scene.obstacles_combined)}")
    """
    builder = B1KSceneConfigBuilder(
        map_resolution=map_resolution,
        obstacle_extraction_method=obstacle_method
    )

    return builder.build_from_scene_dir(
        scene_dir=scene_dir,
        floor=floor,
        include_map_obstacles=include_map_obstacles,
        include_object_obstacles=include_object_obstacles,
        use_no_door_map=use_no_door_map,
        **kwargs
    )


def create_task_from_scene(
    scene_config: B1KSceneConfig,
    start_pos: Optional[Tuple[float, float]] = None,
    goal_pos: Optional[Tuple[float, float]] = None,
    goal_object_name: Optional[str] = None,
    random_start_goal: bool = False,
    seed: Optional[int] = None
) -> Dict:
    """
    Create a path planning task from a scene configuration.

    Args:
        scene_config: Scene configuration
        start_pos: Start position (x, y). If None, must specify random_start_goal or goal_object_name
        goal_pos: Goal position (x, y). If None, must specify random_start_goal or goal_object_name
        goal_object_name: Name of object to navigate to
        random_start_goal: If True, randomly sample start and goal
        seed: Random seed for sampling

    Returns:
        Task dictionary with start_pos, goal_pos, obstacles, etc.
    """
    if seed is not None:
        np.random.seed(seed)

    def is_position_navigable(pos: Tuple[float, float]) -> bool:
        """Check if a position is navigable using the binary map"""
        x, y = pos

        # Check bounds
        if x < scene_config.x_min or x > scene_config.x_max:
            return False
        if y < scene_config.y_min or y > scene_config.y_max:
            return False

        # Convert to pixel coordinates
        world_xy = np.array([[x, y]])
        height, width = scene_config.binary_map.shape

        pixel_xy = world_xy / scene_config.map_resolution + np.array([[width / 2.0, height / 2.0]])
        row = int(height - pixel_xy[0, 1])
        col = int(pixel_xy[0, 0])

        # Check pixel bounds
        if row < 0 or row >= height or col < 0 or col >= width:
            return False

        # Check if free (255 = free, 0 = occupied)
        return scene_config.binary_map[row, col] == 255

    # Determine start and goal
    if random_start_goal:
        # Sample random navigable positions with proper validation
        max_attempts = 10000
        start_pos = None
        goal_pos = None

        # Add margin to avoid edges
        margin = 1.0  # meters
        x_range = (scene_config.x_min + margin, scene_config.x_max - margin)
        y_range = (scene_config.y_min + margin, scene_config.y_max - margin)

        # Sample start position
        for attempt in range(max_attempts):
            x = np.random.uniform(*x_range)
            y = np.random.uniform(*y_range)
            candidate = (x, y)

            if is_position_navigable(candidate):
                start_pos = candidate
                break

        if start_pos is None:
            # Fallback: try center of map
            center = (0.0, 0.0)
            if is_position_navigable(center):
                start_pos = center
            else:
                raise ValueError("Could not find navigable start position after {} attempts".format(max_attempts))

        # Sample goal position (ensure some minimum distance from start)
        min_distance = 2.0  # meters
        for attempt in range(max_attempts):
            x = np.random.uniform(*x_range)
            y = np.random.uniform(*y_range)
            candidate = (x, y)

            # Check navigable and minimum distance
            if is_position_navigable(candidate):
                dist = np.sqrt((candidate[0] - start_pos[0])**2 + (candidate[1] - start_pos[1])**2)
                if dist >= min_distance:
                    goal_pos = candidate
                    break

        if goal_pos is None:
            # Fallback: try some offset from start
            for offset in [(3, 0), (0, 3), (-3, 0), (0, -3), (3, 3), (-3, -3)]:
                candidate = (start_pos[0] + offset[0], start_pos[1] + offset[1])
                if is_position_navigable(candidate):
                    goal_pos = candidate
                    break

            if goal_pos is None:
                raise ValueError("Could not find navigable goal position after {} attempts".format(max_attempts))

    elif goal_object_name is not None:
        # Use object position as goal
        if goal_object_name in scene_config.object_data.object_dict:
            obj = scene_config.object_data.object_dict[goal_object_name]
            goal_pos = tuple(obj.position_2d)
        else:
            raise ValueError(f"Object not found: {goal_object_name}")

    if start_pos is None or goal_pos is None:
        raise ValueError("Must specify start_pos and goal_pos, or use random_start_goal=True")

    return {
        'scene_name': scene_config.scene_name,
        'start_pos': start_pos,
        'goal_pos': goal_pos,
        'obstacles': scene_config.obstacles_combined,
        'map_bounds': {
            'x_min': scene_config.x_min,
            'x_max': scene_config.x_max,
            'y_min': scene_config.y_min,
            'y_max': scene_config.y_max
        },
        'binary_map': scene_config.binary_map,
        'map_resolution': scene_config.map_resolution
    }


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python b1k_scene_config.py <path_to_scene_dir>")
        print("\nExample:")
        print("  python b1k_scene_config.py /datasets/behavior-1k-assets/scenes/Beechwood_1_int")
        sys.exit(1)

    scene_dir = sys.argv[1]

    print(f"Loading scene from: {scene_dir}")
    scene_config = load_b1k_scene(
        scene_dir,
        floor=0,
        include_map_obstacles=False,  # Use objects only for cleaner obstacle list
        include_object_obstacles=True,
        furniture_only=True
    )

    print(f"\nScene: {scene_config.scene_name}")
    print(f"Map bounds: x=[{scene_config.x_min:.1f}, {scene_config.x_max:.1f}], "
          f"y=[{scene_config.y_min:.1f}, {scene_config.y_max:.1f}]")
    print(f"Map resolution: {scene_config.map_resolution} m/pixel")
    print(f"Map size: {scene_config.binary_map.shape}")

    print(f"\nObstacles:")
    print(f"  From map: {len(scene_config.obstacles_from_map)}")
    print(f"  From objects: {len(scene_config.obstacles_from_objects)}")
    print(f"  Total: {len(scene_config.obstacles_combined)}")

    print(f"\nObjects:")
    print(f"  Total: {len(scene_config.object_data.objects)}")
    print(f"  Categories: {sorted(scene_config.object_data.categories)}")

    # Create a sample task
    print(f"\nCreating sample navigation task...")
    task = create_task_from_scene(
        scene_config,
        random_start_goal=True,
        seed=42
    )

    print(f"  Start: ({task['start_pos'][0]:.2f}, {task['start_pos'][1]:.2f})")
    print(f"  Goal: ({task['goal_pos'][0]:.2f}, {task['goal_pos'][1]:.2f})")
    print(f"  Obstacles: {len(task['obstacles'])}")

    # Show obstacle format (AUDR compatible)
    if len(task['obstacles']) > 0:
        print(f"\nFirst 3 obstacles (AUDR format):")
        for obs in task['obstacles'][:3]:
            type_str = "circle" if obs[0] == 0 else "square"
            print(f"  ({obs[0]}, {obs[1]:.2f}, {obs[2]:.2f}, {obs[3]:.2f}) - {type_str}")
