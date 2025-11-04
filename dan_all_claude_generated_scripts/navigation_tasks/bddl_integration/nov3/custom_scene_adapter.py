#!/usr/bin/env python3
"""
Custom Scene Adapter for Nov3 Dataset

Provides B1K-compatible interface for custom annotated floor plan.
Converts pixel coordinates to world coordinates and creates scene configuration.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from PIL import Image


@dataclass
class CustomObjectInfo:
    """Container for custom object information"""
    name: str
    category: str
    position_pixel: np.ndarray  # (x, y) in pixels
    position_2d: np.ndarray     # (x, y) in meters (world coordinates)
    metadata: Optional[Dict] = None


@dataclass
class CustomSceneConfig:
    """
    Custom scene configuration compatible with B1K scene config.

    Provides the same interface as B1KSceneConfig so the framework
    can use it without modification.
    """
    scene_name: str
    binary_map: np.ndarray       # 2D binary map (255=navigable, 0=obstacle)
    map_resolution: float        # meters per pixel
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    objects: List[CustomObjectInfo]
    object_dict: Dict[str, CustomObjectInfo]

    # Room positions (computed from annotations)
    rooms: Dict[str, Tuple[float, float]]

    # Obstacles (from binary map)
    obstacles: List[Dict[str, Any]]


class CustomSceneAdapter:
    """
    Adapter for custom annotated floor plan.

    Provides B1K-compatible interface for the robust navigation framework.
    """

    def __init__(
        self,
        map_path: str,
        annotations_path: str,
        map_resolution: float = 0.05  # meters per pixel (5cm/pixel)
    ):
        """
        Initialize custom scene adapter.

        Args:
            map_path: Path to floor plan image (PNG)
            annotations_path: Path to annotations JSON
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

        # Convert annotations to objects
        self.objects = self._create_objects()
        self.object_dict = {obj.name: obj for obj in self.objects}

        # Extract rooms
        self.rooms = self._extract_rooms()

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
        """Load annotations from JSON file."""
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

    def _create_objects(self) -> List[CustomObjectInfo]:
        """
        Create object list from annotations.

        Returns:
            List of CustomObjectInfo with world coordinates
        """
        objects = []

        for name, data in self.annotations.items():
            # Get pixel position
            pixel_x = data['x']
            pixel_y = data['y']
            category = data['category']

            # Convert to world coordinates
            world_x, world_y = self._pixel_to_world(pixel_x, pixel_y)

            obj = CustomObjectInfo(
                name=name,
                category=category,
                position_pixel=np.array([pixel_x, pixel_y]),
                position_2d=np.array([world_x, world_y]),
                metadata={
                    'category': category,
                    'pixel_coords': [pixel_x, pixel_y]
                }
            )

            objects.append(obj)

        return objects

    def _extract_rooms(self) -> Dict[str, Tuple[float, float]]:
        """
        Extract room positions from objects.

        Returns:
            Dictionary mapping room names to (x, y) positions
        """
        rooms = {}

        for obj in self.objects:
            if obj.category == 'Rooms':
                rooms[obj.name] = (obj.position_2d[0], obj.position_2d[1])

        return rooms

    def get_scene_config(self) -> CustomSceneConfig:
        """
        Get scene configuration compatible with B1K framework.

        Returns:
            CustomSceneConfig that can be used like B1KSceneConfig
        """
        return CustomSceneConfig(
            scene_name='custom_nov3',
            binary_map=self.binary_map,
            map_resolution=self.map_resolution,
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            objects=self.objects,
            object_dict=self.object_dict,
            rooms=self.rooms,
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

    def visualize(self, save_path: Optional[str] = None):
        """
        Visualize the scene with annotations.

        Args:
            save_path: Optional path to save visualization
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 12))

        # Show binary map
        ax.imshow(self.binary_map, cmap='gray', origin='upper')

        # Color mapping for categories
        category_colors = {
            'Rooms': 'cyan',
            'Furniture & Fixtures': 'yellow',
            'Containers & Storage': 'orange',
            'Objects': 'lime'
        }

        # Plot annotations
        for obj in self.objects:
            pixel_x, pixel_y = obj.position_pixel
            color = category_colors.get(obj.category, 'red')

            ax.plot(pixel_x, pixel_y, 'o', color=color, markersize=8,
                   markeredgecolor='black', markeredgewidth=1)

            # Add label
            ax.text(pixel_x + 10, pixel_y, obj.name, fontsize=6,
                   color='white', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=color, label=cat)
            for cat, color in category_colors.items()
        ]
        ax.legend(handles=legend_elements, loc='upper right')

        ax.set_title('Custom Scene: Annotated Floor Plan', fontsize=14)
        ax.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()

    def get_statistics(self) -> Dict:
        """Get scene statistics."""
        height, width = self.binary_map.shape
        navigable = np.sum(self.binary_map == 255)
        obstacle = np.sum(self.binary_map == 0)

        categories = {}
        for obj in self.objects:
            cat = obj.category
            categories[cat] = categories.get(cat, 0) + 1

        return {
            'map_size': f'{width}x{height} pixels',
            'world_size': f'{width * self.map_resolution:.1f}x{height * self.map_resolution:.1f} meters',
            'map_resolution': f'{self.map_resolution}m/pixel',
            'navigable_pixels': navigable,
            'obstacle_pixels': obstacle,
            'navigable_percent': f'{navigable / (width * height) * 100:.1f}%',
            'total_objects': len(self.objects),
            'categories': categories,
            'rooms': list(self.rooms.keys())
        }


def load_custom_scene(nov3_dir: str) -> CustomSceneConfig:
    """
    Convenience function to load custom scene.

    Args:
        nov3_dir: Path to nov3 directory

    Returns:
        CustomSceneConfig
    """
    nov3_path = Path(nov3_dir)

    map_path = nov3_path / "dan_nov3_test_floor.png"
    annotations_path = nov3_path / "map_annotations.json"

    if not map_path.exists():
        raise FileNotFoundError(f"Map not found: {map_path}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations not found: {annotations_path}")

    adapter = CustomSceneAdapter(
        map_path=str(map_path),
        annotations_path=str(annotations_path),
        map_resolution=0.05  # 5cm per pixel
    )

    return adapter.get_scene_config()


if __name__ == "__main__":
    # Test the adapter
    import sys

    nov3_dir = Path(__file__).parent

    print("="*70)
    print("CUSTOM SCENE ADAPTER TEST")
    print("="*70)

    # Load scene
    print("\nLoading custom scene...")
    adapter = CustomSceneAdapter(
        map_path=str(nov3_dir / "dan_nov3_test_floor.png"),
        annotations_path=str(nov3_dir / "map_annotations.json")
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

    # Show some example conversions
    print("\nExample Coordinate Conversions:")
    examples = ['kitchen', 'living_room', 'refrigerator', 'coffee_table']
    for name in examples:
        if name in adapter.object_dict:
            obj = adapter.object_dict[name]
            pixel = obj.position_pixel
            world = obj.position_2d
            print(f"  {name:20s}: Pixel ({pixel[0]:7.1f}, {pixel[1]:7.1f}) → World ({world[0]:7.2f}, {world[1]:7.2f})m")

    # Get scene config
    print("\nCreating scene config...")
    scene_config = adapter.get_scene_config()
    print(f"  ✓ Scene config created: {scene_config.scene_name}")
    print(f"  ✓ Bounds: X=[{scene_config.x_min:.1f}, {scene_config.x_max:.1f}], Y=[{scene_config.y_min:.1f}, {scene_config.y_max:.1f}]")
    print(f"  ✓ Objects: {len(scene_config.objects)}")
    print(f"  ✓ Rooms: {len(scene_config.rooms)}")

    # Visualize
    print("\nGenerating visualization...")
    adapter.visualize(save_path=str(nov3_dir / "scene_visualization.png"))

    print("\n" + "="*70)
    print("✓ Custom scene adapter working correctly!")
    print("="*70)
