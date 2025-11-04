"""
Hierarchical Nov3 Planning Environment

Provides hierarchical environment interface for LLM-generated planning code.
Supports room-object relationships and intelligent robot spawn logic.
"""

import numpy as np
from typing import Tuple, Dict, List, Optional, Set
from pathlib import Path

from hierarchical_scene_adapter import load_hierarchical_scene, HierarchicalSceneConfig
from hierarchical_semantic_mapper import HierarchicalSemanticMapper


class HierarchicalPlanningEnv:
    """
    Hierarchical environment for executing LLM-generated planning code.

    Provides:
    - Binary occupancy map
    - Collision checking (is_navigable)
    - Hierarchical structure (rooms → objects)
    - Intelligent robot spawn logic
    - Hierarchical waypoint resolution
    """

    def __init__(
        self,
        scene_config: HierarchicalSceneConfig,
        semantic_mapper: HierarchicalSemanticMapper,
        spawn_room: Optional[str] = None
    ):
        """
        Initialize hierarchical planning environment.

        Args:
            scene_config: Loaded hierarchical scene configuration
            semantic_mapper: Hierarchical semantic location mapper
            spawn_room: Optional room to spawn robot (None = auto-select)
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

        # Hierarchical structure
        self.rooms = scene_config.rooms
        self.room_objects = scene_config.room_objects

        # Robot spawn
        self.spawn_room = spawn_room
        self.start_pos = None  # Will be set by determine_spawn_position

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

    def get_room_for_object(self, object_name: str) -> Optional[str]:
        """Get the room that contains an object."""
        if object_name in self.scene_config.object_dict:
            return self.scene_config.object_dict[object_name].parent_room
        return None

    def is_room(self, name: str) -> bool:
        """Check if a name refers to a room."""
        return name in self.rooms

    def resolve_waypoint(self, name: str) -> Optional[Tuple[float, float]]:
        """
        Resolve waypoint name to position.

        Handles common synonyms automatically.

        Args:
            name: Waypoint name (e.g., 'kitchen', 'refrigerator', 'fridge')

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

    def extract_rooms_from_task(self, task_description: str, waypoint_names: List[str]) -> Set[str]:
        """
        Extract rooms mentioned in task from waypoint names.

        Args:
            task_description: Natural language task description
            waypoint_names: List of waypoint names from task

        Returns:
            Set of room names mentioned in task
        """
        task_rooms = set()

        for name in waypoint_names:
            # Check if it's directly a room
            if self.is_room(name):
                task_rooms.add(name)
            else:
                # Check if it's an object and get its parent room
                room = self.get_room_for_object(name)
                if room:
                    task_rooms.add(room)

        return task_rooms

    def determine_spawn_position(
        self,
        task_description: str,
        waypoint_names: List[str],
        spawn_room: Optional[str] = None
    ) -> Tuple[float, float]:
        """
        Determine robot spawn position based on task.

        Strategy:
        1. Identify rooms involved in task
        2. Spawn in a different room not involved in task
        3. Default priority: bedroom > garage > corridor
        4. If all rooms involved, use furthest room from first waypoint

        Args:
            task_description: Natural language task description
            waypoint_names: List of waypoint names in task
            spawn_room: Optional specific room to spawn in

        Returns:
            (x, y) spawn position
        """
        # If spawn room explicitly specified, use it
        if spawn_room and spawn_room in self.rooms:
            self.spawn_room = spawn_room
            return self.rooms[spawn_room]

        # Extract rooms involved in task
        task_rooms = self.extract_rooms_from_task(task_description, waypoint_names)

        # Find uninvolved rooms
        all_rooms = set(self.rooms.keys())
        uninvolved_rooms = all_rooms - task_rooms

        # Priority order for spawn rooms (prefer neutral starting locations)
        spawn_priority = ['bedroom', 'garage', 'corridor', 'laundry_room']

        # Try priority rooms first
        for room in spawn_priority:
            if room in uninvolved_rooms:
                self.spawn_room = room
                pos = self.rooms[room]
                print(f"  ✓ Robot spawned in: {room} (uninvolved in task)")
                return pos

        # If no priority rooms available, use any uninvolved room
        if uninvolved_rooms:
            chosen_room = sorted(uninvolved_rooms)[0]  # Deterministic choice
            self.spawn_room = chosen_room
            pos = self.rooms[chosen_room]
            print(f"  ✓ Robot spawned in: {chosen_room} (uninvolved in task)")
            return pos

        # All rooms involved - use furthest from first task waypoint
        if waypoint_names and task_rooms:
            first_waypoint_pos = self.resolve_waypoint(waypoint_names[0])
            if first_waypoint_pos:
                furthest_room = None
                max_distance = -1

                for room_name, room_pos in self.rooms.items():
                    if room_name not in task_rooms:
                        continue
                    distance = np.linalg.norm(
                        np.array(room_pos) - np.array(first_waypoint_pos)
                    )
                    if distance > max_distance:
                        max_distance = distance
                        furthest_room = room_name

                if furthest_room:
                    self.spawn_room = furthest_room
                    pos = self.rooms[furthest_room]
                    print(f"  ✓ Robot spawned in: {furthest_room} (furthest from task start)")
                    return pos

        # Fallback: use bedroom
        fallback_room = 'bedroom'
        if fallback_room in self.rooms:
            self.spawn_room = fallback_room
            pos = self.rooms[fallback_room]
            print(f"  ✓ Robot spawned in: {fallback_room} (fallback)")
            return pos

        # Last resort: use first available room
        first_room = list(self.rooms.keys())[0]
        self.spawn_room = first_room
        pos = self.rooms[first_room]
        print(f"  ✓ Robot spawned in: {first_room} (default)")
        return pos

    def get_available_locations(self) -> Dict[str, List[str]]:
        """
        Get all available room and object names.

        Returns:
            Dictionary with 'rooms' and 'objects' lists
        """
        rooms = list(self.rooms.keys())
        objects = [
            obj.name for obj in self.scene_config.objects
            if obj.object_type != 'room'
        ]

        return {
            'rooms': rooms,
            'objects': objects
        }

    def get_hierarchical_info(self) -> Dict:
        """
        Get hierarchical structure information for LLM prompts.

        Returns:
            Dictionary with room-object relationships
        """
        # Build object-to-room mapping
        object_rooms = {}
        for obj in self.scene_config.objects:
            if obj.parent_room:
                object_rooms[obj.name] = obj.parent_room

        return {
            'room_objects': self.room_objects,  # room -> [objects]
            'object_rooms': object_rooms,       # object -> room
            'rooms': list(self.rooms.keys()),
            'hierarchical': True
        }

    def get_env_info(self) -> Dict:
        """
        Get environment information for LLM prompts.

        Returns:
            Dictionary with map bounds, resolution, hierarchical info, etc.
        """
        return {
            'x_min': self.x_min,
            'x_max': self.x_max,
            'y_min': self.y_min,
            'y_max': self.y_max,
            'map_resolution': self.map_resolution,
            'map_size': f'{self.width}x{self.height} pixels',
            'world_size': f'{self.width * self.map_resolution:.1f}x{self.height * self.map_resolution:.1f}m',
            'hierarchical': True,
            'num_rooms': len(self.rooms),
            'spawn_room': self.spawn_room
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
        Visualize path on map with hierarchical annotations.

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

        # Plot room centers (hierarchical context)
        for room_name, room_pos in self.rooms.items():
            circle = Circle(room_pos, radius=1.0, color='blue', alpha=0.2, zorder=2)
            ax.add_patch(circle)
            ax.text(room_pos[0], room_pos[1], room_name,
                   fontsize=10, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.6),
                   zorder=3)

        # Plot spawn position if available
        if self.start_pos and self.spawn_room:
            spawn_circle = Circle(self.start_pos, radius=0.8, color='purple', alpha=0.4, zorder=4)
            ax.add_patch(spawn_circle)
            ax.plot(self.start_pos[0], self.start_pos[1], 'mo', markersize=15,
                   label=f'Spawn ({self.spawn_room})', markeredgewidth=2, zorder=5)

        # Plot waypoints if provided
        if waypoint_positions and show_waypoint_labels:
            for i, (name, pos) in enumerate(waypoint_positions.items()):
                # Determine if it's a room or object
                is_room = self.is_room(name)
                color = 'blue' if is_room else 'cyan'
                marker = 's' if is_room else 'o'

                # Draw waypoint marker
                circle = Circle(pos, radius=0.5, color=color, alpha=0.5, zorder=5)
                ax.add_patch(circle)

                # Add label with number and room context
                room_context = ""
                if not is_room:
                    parent_room = self.get_room_for_object(name)
                    if parent_room:
                        room_context = f" ({parent_room})"

                ax.annotate(
                    f"{i+1}. {name}{room_context}",
                    xy=pos,
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7),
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

            # Add direction arrows
            num_arrows = min(15, max(5, len(path) // 15))
            if num_arrows > 0 and len(path) > 2:
                arrow_indices = np.linspace(len(path)//10, len(path)-len(path)//10, num_arrows, dtype=int)
                for idx in arrow_indices:
                    if idx < len(path) - 1:
                        dx = path[idx+1, 0] - path[idx, 0]
                        dy = path[idx+1, 1] - path[idx, 1]
                        length = np.sqrt(dx**2 + dy**2)
                        if length > 0:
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
        from matplotlib.patches import Circle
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

        ax.set_title(
            f"TASK FAILED at {error_stage}",
            fontsize=14,
            fontweight='bold',
            color='red'
        )

        ax.set_xlabel('X (meters)', fontsize=11)
        ax.set_ylabel('Y (meters)', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Failure diagnostic saved: {save_path}")
        plt.close()


def create_hierarchical_planning_env(nov3_dir: str, spawn_room: Optional[str] = None) -> HierarchicalPlanningEnv:
    """
    Create hierarchical Nov3 planning environment from directory.

    Args:
        nov3_dir: Path to nov3 directory
        spawn_room: Optional specific room to spawn robot

    Returns:
        HierarchicalPlanningEnv instance
    """
    scene_config = load_hierarchical_scene(nov3_dir)
    semantic_mapper = HierarchicalSemanticMapper(scene_config)

    return HierarchicalPlanningEnv(scene_config, semantic_mapper, spawn_room)


if __name__ == "__main__":
    from pathlib import Path

    print("="*70)
    print("HIERARCHICAL PLANNING ENVIRONMENT TEST")
    print("="*70)

    # Create environment
    nov3_dir = Path(__file__).parent
    env = create_hierarchical_planning_env(str(nov3_dir))

    # Test hierarchical queries
    print("\nHierarchical Structure:")
    for room, objects in env.room_objects.items():
        print(f"  {room}: {len(objects)} objects")

    # Test spawn logic
    print("\nTesting spawn logic:")
    test_tasks = [
        ("Task 1", "Go to the fridge in the kitchen", ['kitchen', 'refrigerator']),
        ("Task 2", "Bring mail from outside", ['outside', 'mailbox']),
        ("Task 3", "Clean the bedroom", ['bedroom', 'bed'])
    ]

    for task_name, task_desc, waypoints in test_tasks:
        print(f"\n{task_name}: {task_desc}")
        spawn_pos = env.determine_spawn_position(task_desc, waypoints)
        print(f"  Spawn position: ({spawn_pos[0]:.2f}, {spawn_pos[1]:.2f})")

    # Test waypoint resolution
    print("\nTesting waypoint resolution:")
    test_waypoints = ['kitchen', 'living_room', 'refrigerator', 'coffee_table']

    for wp in test_waypoints:
        pos = env.resolve_waypoint(wp)
        room = env.get_room_for_object(wp) if not env.is_room(wp) else None
        room_str = f" (in {room})" if room else " (room)"
        if pos:
            print(f"  ✓ {wp:20s} → ({pos[0]:7.2f}, {pos[1]:7.2f}){room_str}")
        else:
            print(f"  ✗ {wp:20s} → NOT FOUND")

    print("\n" + "="*70)
    print("✓ Hierarchical planning environment working!")
    print("="*70)
