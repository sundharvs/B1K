"""
Nov3 Planning Environment

Provides environment interface for LLM-generated planning code.
Compatible with planning APIs (A*, RRT, MILP TSP).
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from pathlib import Path

from custom_scene_adapter import load_custom_scene, CustomSceneConfig
from custom_semantic_mapper import CustomSemanticMapper


class Nov3PlanningEnv:
    """
    Environment for executing LLM-generated planning code.

    Provides:
    - Binary occupancy map
    - Collision checking (is_navigable)
    - Map bounds and resolution
    - Waypoint positions
    """

    def __init__(self, scene_config: CustomSceneConfig, semantic_mapper: CustomSemanticMapper):
        """
        Initialize planning environment.

        Args:
            scene_config: Loaded scene configuration
            semantic_mapper: Semantic location mapper
        """
        self.scene_config = scene_config
        self.semantic_mapper = semantic_mapper

        # Map data
        self.binary_map = scene_config.binary_map
        self._binary_map = self.binary_map  # Alias for planning API compatibility
        self.map_resolution = scene_config.map_resolution
        self.x_min = scene_config.x_min
        self.x_max = scene_config.x_max
        self.y_min = scene_config.y_min
        self.y_max = scene_config.y_max

        self.height, self.width = self.binary_map.shape

        # Planning state (for planning API compatibility)
        self.start_pos = None
        self.goal_pos = None

        # Task description (will be set by executor)
        self.description = ""

    def world_to_pixel(self, world_coords: np.ndarray) -> np.ndarray:
        """
        Convert world coordinates to pixel coordinates.

        Args:
            world_coords: (N, 2) array of (x, y) positions in meters

        Returns:
            (N, 2) array of (pixel_x, pixel_y) positions
        """
        world_coords = np.atleast_2d(world_coords)
        pixel_x = (world_coords[:, 0] / self.map_resolution + self.width / 2).astype(int)
        pixel_y = (self.height / 2 - world_coords[:, 1] / self.map_resolution).astype(int)
        return np.column_stack([pixel_x, pixel_y])

    def pixel_to_world(self, pixel_coords: np.ndarray) -> np.ndarray:
        """
        Convert pixel coordinates to world coordinates.

        Args:
            pixel_coords: (N, 2) array of (pixel_x, pixel_y) positions

        Returns:
            (N, 2) array of (x, y) positions in meters
        """
        pixel_coords = np.atleast_2d(pixel_coords)
        x = (pixel_coords[:, 0] - self.width / 2) * self.map_resolution
        y = (self.height / 2 - pixel_coords[:, 1]) * self.map_resolution
        return np.column_stack([x, y])

    def is_navigable(self, pos: Tuple[float, float]) -> bool:
        """
        Check if position is navigable (collision-free).

        Args:
            pos: (x, y) position in world coordinates

        Returns:
            True if navigable, False if obstacle or out of bounds
        """
        x, y = pos

        # Convert to pixel coordinates
        pixel_x = int(x / self.map_resolution + self.width / 2)
        pixel_y = int(self.height / 2 - y / self.map_resolution)

        # Check bounds
        if not (0 <= pixel_x < self.width and 0 <= pixel_y < self.height):
            return False

        # Check occupancy
        return self.binary_map[pixel_y, pixel_x] == 255

    def resolve_waypoint(self, name: str) -> Optional[Tuple[float, float]]:
        """
        Resolve waypoint name to position.

        Handles common synonyms automatically:
        - 'counter' → 'kitchen_counter'
        - 'fridge' → 'refrigerator'
        - etc.

        Args:
            name: Waypoint name (e.g., 'kitchen', 'refrigerator', 'counter')

        Returns:
            (x, y) position or None if not found
        """
        # Common synonyms
        synonyms = {
            'fridge': 'refrigerator',
            'washer': 'washing_machine',
            'counter': 'kitchen_counter',
            'countertop': 'kitchen_counter',
            'table': 'coffee_table',
            'cabinet': 'kitchen_cabinet',
        }

        # Try direct lookup first
        loc = self.semantic_mapper.get_location(name)
        if loc:
            return (loc.position_2d[0], loc.position_2d[1])

        # Try synonym if available
        if name.lower() in synonyms:
            canonical_name = synonyms[name.lower()]
            loc = self.semantic_mapper.get_location(canonical_name)
            if loc:
                return (loc.position_2d[0], loc.position_2d[1])

        return None

    def get_waypoint_positions(self, waypoint_names: List[str]) -> Dict[str, Tuple[float, float]]:
        """
        Resolve multiple waypoints to positions.

        Args:
            waypoint_names: List of waypoint names

        Returns:
            Dictionary mapping names to (x, y) positions
        """
        positions = {}
        for name in waypoint_names:
            pos = self.resolve_waypoint(name)
            if pos:
                positions[name] = pos
        return positions

    def get_available_locations(self) -> Dict[str, List[str]]:
        """
        Get all available room and object names.

        Returns:
            Dictionary with 'rooms' and 'objects' lists
        """
        stats = self.semantic_mapper.get_statistics()
        rooms = stats['rooms']
        objects = [obj.name for obj in self.scene_config.objects if obj.category != 'Rooms']

        return {
            'rooms': rooms,
            'objects': objects
        }

    def get_env_info(self) -> Dict:
        """
        Get environment information for LLM prompts.

        Returns:
            Dictionary with map bounds, resolution, etc.
        """
        return {
            'x_min': self.x_min,
            'x_max': self.x_max,
            'y_min': self.y_min,
            'y_max': self.y_max,
            'map_resolution': self.map_resolution,
            'map_size': f'{self.width}x{self.height} pixels',
            'world_size': f'{self.width * self.map_resolution:.1f}x{self.height * self.map_resolution:.1f}m'
        }

    def visualize_path(
        self,
        path: np.ndarray,
        save_path: Optional[str] = None,
        waypoint_positions: Optional[Dict[str, Tuple[float, float]]] = None,
        title: str = "Navigation Path",
        show_waypoint_labels: bool = True,
        path_info: Optional[Dict] = None
    ):
        """
        Visualize path on map with enhanced annotations.

        Args:
            path: (N, 2) numpy array of waypoints
            save_path: Optional path to save visualization
            waypoint_positions: Optional dict of waypoint names to positions
            title: Plot title
            show_waypoint_labels: Whether to show waypoint labels
            path_info: Optional dict with path metrics (length, APIs used, etc.)
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        fig, ax = plt.subplots(figsize=(14, 14))

        # Show binary map
        ax.imshow(self.binary_map, cmap='gray', origin='upper', extent=[
            self.x_min, self.x_max, self.y_min, self.y_max
        ])

        # Plot waypoints if provided
        if waypoint_positions and show_waypoint_labels:
            for i, (name, pos) in enumerate(waypoint_positions.items()):
                # Draw waypoint circle
                circle = Circle(pos, radius=0.5, color='cyan', alpha=0.5, zorder=5)
                ax.add_patch(circle)

                # Add label with number
                ax.annotate(
                    f"{i+1}. {name}",
                    xy=pos,
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='cyan', alpha=0.7),
                    zorder=6
                )

        # Plot path
        if path is not None and len(path) > 0:
            ax.plot(path[:, 0], path[:, 1], 'r-', linewidth=2.5, label='Path', alpha=0.8, zorder=4)

            # Start marker
            ax.plot(path[0, 0], path[0, 1], 'go', markersize=20, label='Start',
                   markeredgecolor='darkgreen', markeredgewidth=2, zorder=7)

            # Goal marker
            ax.plot(path[-1, 0], path[-1, 1], 'r*', markersize=25, label='Goal',
                   markeredgecolor='darkred', markeredgewidth=2, zorder=7)

            # Add direction arrows along path (enhanced for visibility)
            num_arrows = min(15, max(5, len(path) // 15))  # More arrows for longer paths
            if num_arrows > 0 and len(path) > 2:
                arrow_indices = np.linspace(len(path)//10, len(path)-len(path)//10, num_arrows, dtype=int)
                for idx in arrow_indices:
                    if idx < len(path) - 1:
                        dx = path[idx+1, 0] - path[idx, 0]
                        dy = path[idx+1, 1] - path[idx, 1]
                        # Normalize direction and scale for visibility
                        length = np.sqrt(dx**2 + dy**2)
                        if length > 0:
                            scale = min(1.0, length)  # Adaptive scaling
                            ax.arrow(path[idx, 0], path[idx, 1], dx*0.4, dy*0.4,
                                    head_width=0.6, head_length=0.4, fc='yellow', ec='orange',
                                    alpha=0.9, linewidth=2, zorder=5)

        # Add title with path info
        if path_info:
            info_text = f"{title}\n"
            if 'path_length' in path_info:
                info_text += f"Length: {path_info['path_length']:.2f}m  "
            if 'waypoints' in path_info:
                info_text += f"Waypoints: {path_info['waypoints']}  "
            if 'apis' in path_info:
                info_text += f"APIs: {', '.join(path_info['apis'])}"
            ax.set_title(info_text, fontsize=12, fontweight='bold')
        else:
            ax.set_title(title, fontsize=12, fontweight='bold')

        ax.set_xlabel('X (meters)', fontsize=11)
        ax.set_ylabel('Y (meters)', fontsize=11)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  ✓ Visualization saved: {save_path}")
        else:
            plt.show()

        plt.close()

    def visualize_failure(
        self,
        save_path: str,
        waypoint_positions: Optional[Dict[str, Tuple[float, float]]] = None,
        failed_waypoints: Optional[List[str]] = None,
        error_stage: str = "Unknown",
        error_message: str = ""
    ):
        """
        Create diagnostic visualization for failed tasks.

        Args:
            save_path: Path to save visualization
            waypoint_positions: Waypoints that were successfully resolved
            failed_waypoints: Waypoints that failed to resolve
            error_stage: Stage where failure occurred
            error_message: Error message to display
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle
        import textwrap

        fig, ax = plt.subplots(figsize=(14, 14))

        # Show binary map
        ax.imshow(self.binary_map, cmap='gray', origin='upper', extent=[
            self.x_min, self.x_max, self.y_min, self.y_max
        ])

        # Plot successfully resolved waypoints
        if waypoint_positions:
            for i, (name, pos) in enumerate(waypoint_positions.items()):
                circle = Circle(pos, radius=0.5, color='green', alpha=0.6, zorder=5)
                ax.add_patch(circle)
                ax.annotate(
                    f"✓ {name}",
                    xy=pos,
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.8),
                    zorder=6
                )

        # Plot failed waypoints (if we know their approximate locations)
        if failed_waypoints:
            # Place failed waypoint markers at bottom of plot
            y_pos = self.y_min + 2
            for i, name in enumerate(failed_waypoints):
                x_pos = self.x_min + 5 + i * 3
                ax.plot(x_pos, y_pos, 'rx', markersize=15, markeredgewidth=3)
                ax.annotate(
                    f"✗ {name}\n(unresolved)",
                    xy=(x_pos, y_pos),
                    xytext=(0, -20),
                    textcoords='offset points',
                    fontsize=8,
                    color='red',
                    ha='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='pink', alpha=0.8)
                )

        # Add error info box
        error_text = f"FAILURE: {error_stage}\n\n"
        wrapped_error = textwrap.fill(error_message[:200], width=50)
        error_text += wrapped_error
        if len(error_message) > 200:
            error_text += "..."

        ax.text(
            0.02, 0.98,
            error_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='red', linewidth=2),
            family='monospace'
        )

        # Add stage indicator
        stage_colors = {
            'Waypoint Resolution': 'orange',
            'API Selection': 'purple',
            'Code Generation': 'blue',
            'Code Execution': 'red',
            'Unknown': 'gray'
        }
        stage_color = stage_colors.get(error_stage, 'gray')

        ax.set_title(
            f"TASK FAILED at {error_stage}",
            fontsize=14,
            fontweight='bold',
            color=stage_color,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor=stage_color, linewidth=3)
        )

        ax.set_xlabel('X (meters)', fontsize=11)
        ax.set_ylabel('Y (meters)', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Failure diagnostic saved: {save_path}")
        plt.close()


def create_nov3_planning_env(nov3_dir: str) -> Nov3PlanningEnv:
    """
    Create Nov3 planning environment from directory.

    Args:
        nov3_dir: Path to nov3 directory

    Returns:
        Nov3PlanningEnv instance
    """
    scene_config = load_custom_scene(nov3_dir)
    semantic_mapper = CustomSemanticMapper(scene_config)

    return Nov3PlanningEnv(scene_config, semantic_mapper)


if __name__ == "__main__":
    from pathlib import Path

    print("="*70)
    print("NOV3 PLANNING ENVIRONMENT TEST")
    print("="*70)

    # Create environment
    nov3_dir = Path(__file__).parent
    env = create_nov3_planning_env(str(nov3_dir))

    # Test navigability
    print("\nTesting navigability:")
    test_positions = [
        (0, 0, "Center"),
        (-1.15, 18.02, "Refrigerator"),
        (-7.79, 24.09, "Kitchen"),
        (100, 100, "Out of bounds")
    ]

    for x, y, label in test_positions:
        navigable = env.is_navigable((x, y))
        status = "✓ Navigable" if navigable else "✗ Obstacle/OOB"
        print(f"  {status}: ({x:6.2f}, {y:6.2f}) - {label}")

    # Test waypoint resolution
    print("\nTesting waypoint resolution:")
    test_waypoints = ['kitchen', 'living_room', 'refrigerator', 'coffee_table', 'nonexistent']

    for wp in test_waypoints:
        pos = env.resolve_waypoint(wp)
        if pos:
            print(f"  ✓ {wp:20s} → ({pos[0]:7.2f}, {pos[1]:7.2f})")
        else:
            print(f"  ✗ {wp:20s} → NOT FOUND")

    # Get environment info
    print("\nEnvironment info:")
    info = env.get_env_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    # Get available locations
    print("\nAvailable locations:")
    locations = env.get_available_locations()
    print(f"  Rooms ({len(locations['rooms'])}): {', '.join(locations['rooms'])}")
    print(f"  Objects ({len(locations['objects'])}): {', '.join(locations['objects'][:10])}...")

    print("\n" + "="*70)
    print("✓ Nov3 planning environment working!")
    print("="*70)
