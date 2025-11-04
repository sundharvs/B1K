"""
B1K Object Position Parser

Extracts object positions and metadata from B1K scene JSON files.
Provides utilities to convert 3D object data to 2D navigation-relevant information.
"""

import json
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ObjectInfo:
    """Container for object information"""
    name: str
    category: Optional[str]
    position_3d: np.ndarray  # (x, y, z) in meters
    position_2d: np.ndarray  # (x, y) projection to floor
    orientation: np.ndarray  # Quaternion (qx, qy, qz, qw)
    bounding_box: Optional[Dict] = None  # Optional bounding box info
    metadata: Optional[Dict] = None


@dataclass
class SceneObjectData:
    """Container for all objects in a scene"""
    scene_name: str
    objects: List[ObjectInfo]
    object_dict: Dict[str, ObjectInfo]  # name → ObjectInfo
    categories: Set[str]


class B1KObjectParser:
    """
    Parser for B1K scene JSON files.

    Extracts object positions, orientations, and metadata from scene state files.
    """

    def __init__(self):
        pass

    def load_scene_json(self, json_path: str) -> Dict:
        """
        Load scene JSON file.

        Args:
            json_path: Path to scene JSON file (e.g., Beechwood_1_int_best.json)

        Returns:
            Dictionary containing full scene state
        """
        with open(json_path, 'r') as f:
            return json.load(f)

    def extract_object_registry(self, scene_json: Dict) -> Dict:
        """
        Extract object registry from scene JSON.

        Args:
            scene_json: Full scene JSON dictionary

        Returns:
            Object registry dictionary
        """
        if 'state' in scene_json and 'registry' in scene_json['state']:
            registry = scene_json['state']['registry']
            if 'object_registry' in registry:
                return registry['object_registry']

        # Fallback: try direct access
        if 'object_registry' in scene_json:
            return scene_json['object_registry']

        raise ValueError("Could not find object_registry in scene JSON")

    def parse_object_name(self, obj_name: str) -> Tuple[str, Optional[str], Optional[int]]:
        """
        Parse object name to extract category and instance ID.

        B1K object names typically follow format:
        - "category_hash_id" (e.g., "armchair_vzhxuf_0")
        - "category.synset_id" (e.g., "chair.n.01_0")

        Args:
            obj_name: Object name string

        Returns:
            (full_name, category, instance_id)
        """
        parts = obj_name.rsplit('_', 1)

        if len(parts) == 2:
            category_part = parts[0]
            try:
                instance_id = int(parts[1])
            except ValueError:
                instance_id = None

            # Extract category (before hash or synset)
            if '.' in category_part:
                category = category_part.split('.')[0]
            else:
                # Remove hash part if present
                category_parts = category_part.split('_')
                if len(category_parts) > 1:
                    category = category_parts[0]
                else:
                    category = category_part

            return obj_name, category, instance_id
        else:
            return obj_name, None, None

    def extract_object_position(self, obj_data: Dict) -> Optional[np.ndarray]:
        """
        Extract 3D position from object data.

        Args:
            obj_data: Object dictionary from registry

        Returns:
            (x, y, z) position in meters, or None if not found
        """
        if 'root_link' in obj_data and 'pos' in obj_data['root_link']:
            pos = obj_data['root_link']['pos']
            return np.array(pos, dtype=float)

        return None

    def extract_object_orientation(self, obj_data: Dict) -> Optional[np.ndarray]:
        """
        Extract orientation quaternion from object data.

        Args:
            obj_data: Object dictionary from registry

        Returns:
            (qx, qy, qz, qw) quaternion, or None if not found
        """
        if 'root_link' in obj_data and 'ori' in obj_data['root_link']:
            ori = obj_data['root_link']['ori']
            return np.array(ori, dtype=float)

        return None

    def project_to_2d(self, position_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D position to 2D floor plane.

        Args:
            position_3d: (x, y, z) position

        Returns:
            (x, y) position on floor
        """
        return position_3d[:2]

    def parse_objects(
        self,
        json_path: str,
        filter_categories: Optional[List[str]] = None,
        exclude_categories: Optional[List[str]] = None
    ) -> SceneObjectData:
        """
        Parse all objects from scene JSON.

        Args:
            json_path: Path to scene JSON file
            filter_categories: If provided, only include these categories
            exclude_categories: If provided, exclude these categories

        Returns:
            SceneObjectData with all parsed objects
        """
        # Load scene JSON
        scene_json = self.load_scene_json(json_path)

        # Extract scene name from path
        scene_name = Path(json_path).stem.replace('_best', '')

        # Get object registry
        object_registry = self.extract_object_registry(scene_json)

        # Parse each object
        objects = []
        object_dict = {}
        categories = set()

        for obj_name, obj_data in object_registry.items():
            # Parse name
            full_name, category, instance_id = self.parse_object_name(obj_name)

            # Apply filters
            if filter_categories is not None:
                if category not in filter_categories:
                    continue

            if exclude_categories is not None:
                if category in exclude_categories:
                    continue

            # Extract position and orientation
            position_3d = self.extract_object_position(obj_data)
            orientation = self.extract_object_orientation(obj_data)

            if position_3d is None:
                continue  # Skip objects without position

            position_2d = self.project_to_2d(position_3d)

            # Create ObjectInfo
            obj_info = ObjectInfo(
                name=full_name,
                category=category,
                position_3d=position_3d,
                position_2d=position_2d,
                orientation=orientation if orientation is not None else np.array([0, 0, 0, 1]),
                metadata={'instance_id': instance_id}
            )

            objects.append(obj_info)
            object_dict[full_name] = obj_info

            if category:
                categories.add(category)

        return SceneObjectData(
            scene_name=scene_name,
            objects=objects,
            object_dict=object_dict,
            categories=categories
        )

    def get_objects_by_category(
        self,
        scene_data: SceneObjectData,
        category: str
    ) -> List[ObjectInfo]:
        """
        Get all objects of a specific category.

        Args:
            scene_data: Parsed scene data
            category: Category name (e.g., "chair", "table")

        Returns:
            List of ObjectInfo for matching objects
        """
        return [obj for obj in scene_data.objects if obj.category == category]

    def get_object_positions_2d(
        self,
        scene_data: SceneObjectData,
        object_names: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Get 2D positions of objects.

        Args:
            scene_data: Parsed scene data
            object_names: Optional list of specific object names. If None, return all.

        Returns:
            Dictionary mapping object name → (x, y) position
        """
        if object_names is None:
            return {obj.name: obj.position_2d for obj in scene_data.objects}
        else:
            return {
                name: scene_data.object_dict[name].position_2d
                for name in object_names
                if name in scene_data.object_dict
            }

    def convert_objects_to_obstacles(
        self,
        scene_data: SceneObjectData,
        default_radius: float = 0.5,
        category_radius_map: Optional[Dict[str, float]] = None
    ) -> List[Tuple[int, float, float, float]]:
        """
        Convert objects to AUDR-style obstacles.

        This approximates each object as a circular obstacle for path planning.

        Args:
            scene_data: Parsed scene data
            default_radius: Default obstacle radius in meters
            category_radius_map: Optional mapping from category to radius

        Returns:
            List of obstacles in AUDR format: (type, x, y, radius)
        """
        if category_radius_map is None:
            category_radius_map = {
                'chair': 0.3,
                'armchair': 0.4,
                'table': 0.6,
                'desk': 0.7,
                'sofa': 1.0,
                'bed': 1.2,
                'shelf': 0.5,
                'cabinet': 0.5,
            }

        obstacles = []
        for obj in scene_data.objects:
            # Get radius for this category
            if obj.category and obj.category in category_radius_map:
                radius = category_radius_map[obj.category]
            else:
                radius = default_radius

            # Create obstacle (type=0 for circle)
            x, y = obj.position_2d
            obstacles.append((0, float(x), float(y), float(radius)))

        return obstacles

    def create_goal_positions_from_objects(
        self,
        scene_data: SceneObjectData,
        object_names: List[str]
    ) -> List[Tuple[float, float]]:
        """
        Create goal positions from object names.

        Useful for tasks like "navigate to the chair".

        Args:
            scene_data: Parsed scene data
            object_names: List of object names to use as goals

        Returns:
            List of (x, y) goal positions
        """
        goals = []
        for name in object_names:
            if name in scene_data.object_dict:
                x, y = scene_data.object_dict[name].position_2d
                goals.append((float(x), float(y)))

        return goals


# Convenience functions
def parse_b1k_objects(
    json_path: str,
    filter_categories: Optional[List[str]] = None
) -> SceneObjectData:
    """
    Convenience function to parse B1K scene objects.

    Args:
        json_path: Path to scene JSON file
        filter_categories: Optional list of categories to include

    Returns:
        SceneObjectData

    Example:
        >>> scene_data = parse_b1k_objects(
        ...     '/datasets/behavior-1k-assets/scenes/Beechwood_1_int/json/Beechwood_1_int_best.json'
        ... )
        >>> print(f"Found {len(scene_data.objects)} objects")
        >>> print(f"Categories: {scene_data.categories}")
    """
    parser = B1KObjectParser()
    return parser.parse_objects(json_path, filter_categories=filter_categories)


def get_furniture_obstacles(scene_data: SceneObjectData) -> List[Tuple[int, float, float, float]]:
    """
    Extract furniture objects as obstacles.

    Args:
        scene_data: Parsed scene data

    Returns:
        List of obstacles in AUDR format
    """
    furniture_categories = ['chair', 'armchair', 'table', 'desk', 'sofa', 'bed', 'shelf', 'cabinet']
    parser = B1KObjectParser()

    # Filter to furniture only
    furniture_objects = [obj for obj in scene_data.objects if obj.category in furniture_categories]

    # Create temporary scene data with only furniture
    furniture_scene = SceneObjectData(
        scene_name=scene_data.scene_name,
        objects=furniture_objects,
        object_dict={obj.name: obj for obj in furniture_objects},
        categories={obj.category for obj in furniture_objects if obj.category}
    )

    return parser.convert_objects_to_obstacles(furniture_scene)


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python b1k_object_parser.py <path_to_scene_json>")
        sys.exit(1)

    json_path = sys.argv[1]

    print(f"Parsing objects from: {json_path}")
    scene_data = parse_b1k_objects(json_path)

    print(f"\nScene: {scene_data.scene_name}")
    print(f"Total objects: {len(scene_data.objects)}")
    print(f"Categories found: {sorted(scene_data.categories)}")

    # Show summary by category
    print(f"\nObjects by category:")
    for cat in sorted(scene_data.categories):
        count = len([obj for obj in scene_data.objects if obj.category == cat])
        print(f"  {cat}: {count}")

    # Show first few objects
    print(f"\nFirst 5 objects:")
    for obj in scene_data.objects[:5]:
        print(f"  {obj.name} ({obj.category}): "
              f"pos_2d=({obj.position_2d[0]:.2f}, {obj.position_2d[1]:.2f})")

    # Convert furniture to obstacles
    print(f"\nConverting furniture to obstacles...")
    obstacles = get_furniture_obstacles(scene_data)
    print(f"Generated {len(obstacles)} furniture obstacles")

    if len(obstacles) > 0:
        print(f"\nFirst 5 furniture obstacles (AUDR format):")
        for obs in obstacles[:5]:
            print(f"  (type={obs[0]}, x={obs[1]:.2f}, y={obs[2]:.2f}, r={obs[3]:.2f})")
