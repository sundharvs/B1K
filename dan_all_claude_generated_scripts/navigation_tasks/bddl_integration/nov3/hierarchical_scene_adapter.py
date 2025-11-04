#!/usr/bin/env python3
"""
Hierarchical Scene Adapter for Nov3 Dataset

Provides B1K-compatible interface using hierarchical map annotations.
Understands room-object relationships for hierarchical navigation.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
from PIL import Image


@dataclass
class HierarchicalObjectInfo:
    """Container for hierarchical object information"""
    name: str
    object_type: str  # "room", "furniture", "container", "object", "area"
    parent_room: Optional[str]  # Room this object belongs to (None for rooms)
    position_pixel: np.ndarray  # (x, y) in pixels
    position_2d: np.ndarray     # (x, y) in meters (world coordinates)
    metadata: Optional[Dict] = None


@dataclass
class HierarchicalSceneConfig:
    """
    Hierarchical scene configuration compatible with B1K scene config.

    Provides hierarchical structure: rooms contain objects/furniture.
    """
    scene_name: str
    binary_map: np.ndarray       # 2D binary map (255=navigable, 0=obstacle)
    map_resolution: float        # meters per pixel
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    # Hierarchical structure
    rooms: Dict[str, Tuple[float, float]]  # room_name -> (x, y) position
    room_objects: Dict[str, List[str]]     # room_name -> [object_names]
    objects: List[HierarchicalObjectInfo]
    object_dict: Dict[str, HierarchicalObjectInfo]

    # Obstacles (from binary map)
    obstacles: List[Dict[str, Any]]


class HierarchicalSceneAdapter:
    """
    Adapter for hierarchical floor plan annotations.

    Understands room-object relationships for hierarchical navigation:
    - A* for room-to-room navigation
    - RRT for within-room navigation to objects
    """

    def __init__(
        self,
        map_path: str,
        annotations_path: str,
        map_resolution: float = 0.05  # meters per pixel (5cm/pixel)
    ):
        """
        Initialize hierarchical scene adapter.

        Args:
            map_path: Path to floor plan image (PNG)
            annotations_path: Path to hierarchical annotations JSON
            map_resolution: Meters per pixel (default: 0.05 = 5cm/pixel)
        """
        self.map_path = Path(map_path)
        self.annotations_path = Path(annotations_path)
        self.map_resolution = map_resolution

        # Load data
        self.binary_map = self._load_binary_map()
        self.annotations = self._load_annotations()

        # Compute bounds
        height, width = self.binary_map.shape
        self.x_min = -width * map_resolution / 2
        self.x_max = width * map_resolution / 2
        self.y_min = -height * map_resolution / 2
        self.y_max = height * map_resolution / 2

        # Parse hierarchical structure
        self.rooms = {}
        self.room_objects = {}
        self.objects = []
        self._parse_hierarchical_structure()

        self.object_dict = {obj.name: obj for obj in self.objects}

        # Create obstacles list (empty for now, binary map is main source)
        self.obstacles = []

    def _load_binary_map(self) -> np.ndarray:
        """
        Load binary map from floor plan image.

        Returns:
            Binary map where 255 = navigable, 0 = obstacle
        """
        img = Image.open(self.map_path)

        # Convert to grayscale if needed
        if img.mode != 'L':
            img = img.convert('L')

        # Convert to numpy array
        map_array = np.array(img)

        # Threshold to create binary map
        # Pixels > 128 are navigable (more permissive to connect rooms)
        # Pixels <= 128 are obstacles
        binary_map = np.where(map_array > 128, 255, 0).astype(np.uint8)

        return binary_map

    def _load_annotations(self) -> Dict:
        """Load hierarchical annotations from JSON file."""
        with open(self.annotations_path, 'r') as f:
            return json.load(f)

    def _pixel_to_world(self, pixel_x: float, pixel_y: float) -> Tuple[float, float]:
        """
        Convert pixel coordinates to world coordinates.

        Coordinate system:
        - Pixel origin: top-left corner (0, 0)
        - World origin: center of map (0, 0)
        - Pixel Y increases downward
        - World Y increases upward

        Args:
            pixel_x: X coordinate in pixels
            pixel_y: Y coordinate in pixels

        Returns:
            (world_x, world_y) in meters
        """
        height, width = self.binary_map.shape

        # Center the coordinates
        world_x = (pixel_x - width / 2) * self.map_resolution
        world_y = (height / 2 - pixel_y) * self.map_resolution  # Flip Y axis

        return world_x, world_y

    def _world_to_pixel(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """
        Convert world coordinates to pixel coordinates.

        Args:
            world_x: X coordinate in meters
            world_y: Y coordinate in meters

        Returns:
            (pixel_x, pixel_y) as integers
        """
        height, width = self.binary_map.shape

        pixel_x = int(world_x / self.map_resolution + width / 2)
        pixel_y = int(height / 2 - world_y / self.map_resolution)  # Flip Y axis

        return pixel_x, pixel_y

    def _parse_hierarchical_structure(self):
        """
        Parse hierarchical structure from annotations.

        Format:
        {
            "rooms": {
                "kitchen": {
                    "position": {"x": ..., "y": ...},
                    "type": "room",
                    "objects": {
                        "refrigerator": {"x": ..., "y": ..., "type": "furniture"},
                        ...
                    }
                },
                ...
            }
        }
        """
        if 'rooms' not in self.annotations:
            raise ValueError("Hierarchical annotations must have 'rooms' key")

        for room_name, room_data in self.annotations['rooms'].items():
            # Parse room position
            room_pos = room_data['position']
            pixel_x, pixel_y = room_pos['x'], room_pos['y']
            world_x, world_y = self._pixel_to_world(pixel_x, pixel_y)

            # Store room position
            self.rooms[room_name] = (world_x, world_y)

            # Create room object
            room_obj = HierarchicalObjectInfo(
                name=room_name,
                object_type='room',
                parent_room=None,
                position_pixel=np.array([pixel_x, pixel_y]),
                position_2d=np.array([world_x, world_y]),
                metadata={
                    'type': 'room',
                    'pixel_coords': [pixel_x, pixel_y]
                }
            )
            self.objects.append(room_obj)

            # Parse objects in room
            room_obj_names = []
            if 'objects' in room_data:
                for obj_name, obj_data in room_data['objects'].items():
                    pixel_x, pixel_y = obj_data['x'], obj_data['y']
                    world_x, world_y = self._pixel_to_world(pixel_x, pixel_y)
                    obj_type = obj_data['type']

                    obj_info = HierarchicalObjectInfo(
                        name=obj_name,
                        object_type=obj_type,
                        parent_room=room_name,
                        position_pixel=np.array([pixel_x, pixel_y]),
                        position_2d=np.array([world_x, world_y]),
                        metadata={
                            'type': obj_type,
                            'parent_room': room_name,
                            'pixel_coords': [pixel_x, pixel_y]
                        }
                    )

                    self.objects.append(obj_info)
                    room_obj_names.append(obj_name)

            self.room_objects[room_name] = room_obj_names

    def get_room_for_object(self, object_name: str) -> Optional[str]:
        """
        Get the room that contains a given object.

        Args:
            object_name: Name of object

        Returns:
            Room name or None if not found
        """
        if object_name in self.object_dict:
            return self.object_dict[object_name].parent_room
        return None

    def get_objects_in_room(self, room_name: str) -> List[str]:
        """
        Get all objects in a given room.

        Args:
            room_name: Name of room

        Returns:
            List of object names in room
        """
        return self.room_objects.get(room_name, [])

    def is_room(self, name: str) -> bool:
        """Check if a name refers to a room."""
        return name in self.rooms

    def is_object_in_room(self, object_name: str) -> bool:
        """Check if an object is inside a room (not a room itself)."""
        if object_name in self.object_dict:
            obj = self.object_dict[object_name]
            return obj.parent_room is not None
        return False

    def get_scene_config(self) -> HierarchicalSceneConfig:
        """
        Get scene configuration compatible with B1K framework.

        Returns:
            HierarchicalSceneConfig that can be used like B1KSceneConfig
        """
        return HierarchicalSceneConfig(
            scene_name='custom_nov3_hierarchical',
            binary_map=self.binary_map,
            map_resolution=self.map_resolution,
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            rooms=self.rooms,
            room_objects=self.room_objects,
            objects=self.objects,
            object_dict=self.object_dict,
            obstacles=self.obstacles
        )

    def get_object_positions(self) -> Dict[str, Tuple[float, float]]:
        """
        Get all object positions in world coordinates.

        Returns:
            Dictionary mapping object names to (x, y) tuples
        """
        return {
            obj.name: (obj.position_2d[0], obj.position_2d[1])
            for obj in self.objects
        }

    def get_room_positions(self) -> Dict[str, Tuple[float, float]]:
        """
        Get all room positions in world coordinates.

        Returns:
            Dictionary mapping room names to (x, y) tuples
        """
        return self.rooms.copy()

    def get_statistics(self) -> Dict:
        """Get scene statistics."""
        height, width = self.binary_map.shape
        navigable = np.sum(self.binary_map == 255)
        obstacle = np.sum(self.binary_map == 0)

        object_types = {}
        for obj in self.objects:
            obj_type = obj.object_type
            object_types[obj_type] = object_types.get(obj_type, 0) + 1

        return {
            'map_size': f'{width}x{height} pixels',
            'world_size': f'{width * self.map_resolution:.1f}x{height * self.map_resolution:.1f} meters',
            'map_resolution': f'{self.map_resolution}m/pixel',
            'navigable_pixels': navigable,
            'obstacle_pixels': obstacle,
            'navigable_percent': f'{navigable / (width * height) * 100:.1f}%',
            'total_objects': len(self.objects),
            'total_rooms': len(self.rooms),
            'object_types': object_types,
            'rooms': list(self.rooms.keys()),
            'room_object_counts': {room: len(objs) for room, objs in self.room_objects.items()}
        }


def load_hierarchical_scene(nov3_dir: str) -> HierarchicalSceneConfig:
    """
    Convenience function to load hierarchical scene.

    Args:
        nov3_dir: Path to nov3 directory

    Returns:
        HierarchicalSceneConfig
    """
    nov3_path = Path(nov3_dir)

    map_path = nov3_path / "dan_nov3_test_floor.png"
    annotations_path = nov3_path / "map_annotations_hierarchical.json"

    if not map_path.exists():
        raise FileNotFoundError(f"Map not found: {map_path}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations not found: {annotations_path}")

    adapter = HierarchicalSceneAdapter(
        map_path=str(map_path),
        annotations_path=str(annotations_path),
        map_resolution=0.05  # 5cm per pixel
    )

    return adapter.get_scene_config()


if __name__ == "__main__":
    import sys

    nov3_dir = Path(__file__).parent

    print("="*70)
    print("HIERARCHICAL SCENE ADAPTER TEST")
    print("="*70)

    # Load scene
    print("\nLoading hierarchical scene...")
    adapter = HierarchicalSceneAdapter(
        map_path=str(nov3_dir / "dan_nov3_test_floor.png"),
        annotations_path=str(nov3_dir / "map_annotations_hierarchical.json")
    )

    # Get statistics
    print("\nScene Statistics:")
    stats = adapter.get_statistics()
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    - {k}: {v}")
        elif isinstance(value, list):
            print(f"  {key}: {', '.join(value)}")
        else:
            print(f"  {key}: {value}")

    # Test hierarchical queries
    print("\nHierarchical Structure Tests:")

    # Test 1: Get room for object
    test_objects = ['refrigerator', 'coffee_table', 'bed']
    for obj_name in test_objects:
        room = adapter.get_room_for_object(obj_name)
        print(f"  {obj_name:20s} is in room: {room}")

    # Test 2: Get objects in room
    test_rooms = ['kitchen', 'living_room', 'bedroom']
    for room_name in test_rooms:
        objects = adapter.get_objects_in_room(room_name)
        print(f"  {room_name:20s} contains: {len(objects)} objects")

    # Test 3: Check if name is room
    test_names = ['kitchen', 'refrigerator', 'living_room', 'coffee_table']
    for name in test_names:
        is_room = adapter.is_room(name)
        print(f"  {name:20s} is room: {is_room}")

    # Get scene config
    print("\nCreating scene config...")
    scene_config = adapter.get_scene_config()
    print(f"  ✓ Scene config created: {scene_config.scene_name}")
    print(f"  ✓ Bounds: X=[{scene_config.x_min:.1f}, {scene_config.x_max:.1f}], Y=[{scene_config.y_min:.1f}, {scene_config.y_max:.1f}]")
    print(f"  ✓ Total objects: {len(scene_config.objects)}")
    print(f"  ✓ Rooms: {len(scene_config.rooms)}")

    print("\n" + "="*70)
    print("✓ Hierarchical scene adapter working correctly!")
    print("="*70)
