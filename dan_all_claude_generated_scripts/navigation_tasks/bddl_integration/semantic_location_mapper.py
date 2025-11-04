#!/usr/bin/env python3
"""
Semantic Location Mapper for B1K Environments

Maps semantic location names (rooms, objects) to actual (x, y) coordinates
in B1K scene environments. Integrates with B1K object parser and map data.
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
import re

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "audrere_style_integration/b1k_adapters"))

try:
    from b1k_object_parser import B1KObjectParser, SceneObjectData, ObjectInfo
except ImportError:
    print("Warning: Could not import b1k_object_parser. Make sure path is correct.")
    # Define minimal versions for standalone usage
    @dataclass
    class ObjectInfo:
        name: str
        category: Optional[str]
        position_2d: np.ndarray
        position_3d: np.ndarray
        orientation: np.ndarray
        metadata: Optional[Dict] = None

    @dataclass
    class SceneObjectData:
        scene_name: str
        objects: List[ObjectInfo]
        object_dict: Dict[str, ObjectInfo]
        categories: Set[str]


@dataclass
class SemanticLocation:
    """Represents a semantic location in the environment"""
    name: str  # Semantic name (e.g., "kitchen", "refrigerator")
    location_type: str  # "room", "object", "region"
    position_2d: np.ndarray  # (x, y) in meters
    bounding_box: Optional[Tuple[float, float, float, float]] = None  # (x_min, y_min, x_max, y_max)
    confidence: float = 1.0  # Confidence score for this mapping
    metadata: Optional[Dict] = None  # Additional info


class SemanticLocationMapper:
    """
    Maps semantic location descriptions to geometric coordinates.

    Handles:
    - Object name resolution (e.g., "refrigerator" → "electric_refrigerator_1")
    - Room identification (e.g., "kitchen" → centroid of kitchen region)
    - Fuzzy matching for partial names
    - Instance disambiguation (e.g., "chair_1" vs "chair_2")
    """

    def __init__(self, scene_dir: str, scene_json_path: Optional[str] = None):
        """
        Initialize semantic location mapper.

        Args:
            scene_dir: Path to B1K scene directory
            scene_json_path: Optional path to scene JSON. If None, will look in scene_dir/json/
        """
        self.scene_dir = Path(scene_dir)
        self.scene_json_path = self._find_scene_json(scene_json_path)

        # Parse scene data
        self.parser = B1KObjectParser()
        self.scene_data = self.parser.parse_objects(str(self.scene_json_path))

        # Build semantic mapping indices
        self.object_index = self._build_object_index()
        self.category_index = self._build_category_index()
        self.room_index = self._build_room_index()

        # Cache for computed locations
        self.location_cache: Dict[str, SemanticLocation] = {}

    def _find_scene_json(self, json_path: Optional[str]) -> Path:
        """Find scene JSON file"""
        if json_path:
            return Path(json_path)

        # Look for JSON in standard locations
        json_dir = self.scene_dir / "json"
        if json_dir.exists():
            json_files = list(json_dir.glob("*_best.json"))
            if json_files:
                return json_files[0]

            json_files = list(json_dir.glob("*.json"))
            if json_files:
                return json_files[0]

        # Look in scene_dir directly
        json_files = list(self.scene_dir.glob("*_best.json"))
        if json_files:
            return json_files[0]

        json_files = list(self.scene_dir.glob("*.json"))
        if json_files:
            return json_files[0]

        raise ValueError(f"Could not find scene JSON in {self.scene_dir}")

    def _build_object_index(self) -> Dict[str, List[ObjectInfo]]:
        """
        Build index from object names to ObjectInfo.

        Creates multiple mappings:
        - Full name: "electric_refrigerator_1"
        - Base name: "electric_refrigerator"
        - Category: "refrigerator"
        """
        index = {}

        for obj in self.scene_data.objects:
            # Full name
            full_name = obj.name.lower()
            if full_name not in index:
                index[full_name] = []
            index[full_name].append(obj)

            # Base name (without instance ID)
            base_name = self._extract_base_name(obj.name).lower()
            if base_name not in index:
                index[base_name] = []
            index[base_name].append(obj)

            # Category
            if obj.category:
                category = obj.category.lower()
                if category not in index:
                    index[category] = []
                index[category].append(obj)

        return index

    def _build_category_index(self) -> Dict[str, List[ObjectInfo]]:
        """Build index from categories to objects"""
        index = {}
        for obj in self.scene_data.objects:
            if obj.category:
                cat = obj.category.lower()
                if cat not in index:
                    index[cat] = []
                index[cat].append(obj)
        return index

    def _build_room_index(self) -> Dict[str, SemanticLocation]:
        """
        Build index of room names to their locations.

        B1K doesn't have explicit room annotations, so we use heuristics:
        1. Look for room-related objects (e.g., "kitchen_floor", "bedroom_walls")
        2. Compute centroids of object clusters
        3. Use common object categories to infer rooms

        Returns:
            Dictionary mapping room names to SemanticLocation
        """
        room_index = {}

        # Common room indicators
        room_indicators = {
            'kitchen': ['refrigerator', 'stove', 'oven', 'sink', 'dishwasher', 'microwave'],
            'bedroom': ['bed', 'nightstand', 'dresser', 'wardrobe'],
            'living_room': ['sofa', 'armchair', 'coffee_table', 'television'],
            'dining_room': ['dining_table', 'dining_chair'],
            'bathroom': ['toilet', 'bathtub', 'shower', 'bathroom_sink'],
            'office': ['desk', 'office_chair', 'bookshelf', 'filing_cabinet'],
        }

        # Try to identify rooms by object clusters
        for room_name, indicator_categories in room_indicators.items():
            # Find all objects that indicate this room
            room_objects = []
            for obj in self.scene_data.objects:
                if obj.category and any(ind in obj.category.lower() for ind in indicator_categories):
                    room_objects.append(obj)

            if len(room_objects) >= 1:  # At least one indicator object
                # Compute centroid
                positions = np.array([obj.position_2d for obj in room_objects])
                centroid = np.mean(positions, axis=0)

                # Compute bounding box
                x_min, y_min = np.min(positions, axis=0)
                x_max, y_max = np.max(positions, axis=0)

                # Add some padding
                padding = 1.0  # 1 meter
                bbox = (x_min - padding, y_min - padding, x_max + padding, y_max + padding)

                room_loc = SemanticLocation(
                    name=room_name,
                    location_type='room',
                    position_2d=centroid,
                    bounding_box=bbox,
                    confidence=min(1.0, len(room_objects) / 3.0),  # More objects = higher confidence
                    metadata={'object_count': len(room_objects), 'indicators': indicator_categories}
                )

                room_index[room_name] = room_loc

        return room_index

    def _extract_base_name(self, obj_name: str) -> str:
        """Extract base name without instance ID"""
        # Remove trailing _<number>
        parts = obj_name.rsplit('_', 1)
        if len(parts) == 2:
            try:
                int(parts[1])
                return parts[0]
            except ValueError:
                pass
        return obj_name

    def _normalize_name(self, name: str) -> str:
        """Normalize semantic name for matching"""
        # Convert to lowercase
        name = name.lower()

        # Remove common prefixes/suffixes
        name = re.sub(r'^(the|a|an)\s+', '', name)
        name = re.sub(r'\s+(room|area|zone)$', '', name)

        # Replace spaces/underscores
        name = name.replace(' ', '_')

        # Remove special characters
        name = re.sub(r'[^a-z0-9_]', '', name)

        return name

    def resolve_object(self, semantic_name: str, instance_id: Optional[int] = None) -> Optional[ObjectInfo]:
        """
        Resolve semantic object name to ObjectInfo with multi-level fallback strategy.

        Resolution Strategy:
        1. Exact match (e.g., "electric_refrigerator_1")
        2. Fuzzy match (e.g., "fridge" in "electric_refrigerator")
        3. Semantic similarity (e.g., "sack" → "bag", "mailbox" → "box")
        4. Category expansion (e.g., try related categories)

        Args:
            semantic_name: Semantic name (e.g., "refrigerator", "electric_refrigerator_1")
            instance_id: Optional instance ID for disambiguation

        Returns:
            ObjectInfo if found, None otherwise
        """
        normalized = self._normalize_name(semantic_name)

        # Level 1: Exact match
        if normalized in self.object_index:
            candidates = self.object_index[normalized]

            if instance_id is not None:
                # Filter by instance ID
                for obj in candidates:
                    if obj.metadata and obj.metadata.get('instance_id') == instance_id:
                        return obj

            # Return first candidate
            return candidates[0]

        # Level 2: Fuzzy substring matching
        for key in self.object_index.keys():
            if normalized in key or key in normalized:
                candidates = self.object_index[key]

                if instance_id is not None:
                    for obj in candidates:
                        if obj.metadata and obj.metadata.get('instance_id') == instance_id:
                            return obj

                return candidates[0]

        # Level 3: Semantic similarity - try synonyms and related terms
        semantic_mappings = {
            # Containers
            'sack': ['bag', 'sack', 'pouch', 'backpack', 'grocery', 'shopping'],
            'bag': ['bag', 'sack', 'pouch', 'backpack', 'tote'],
            'box': ['box', 'crate', 'container', 'package', 'carton'],
            'container': ['box', 'bin', 'basket', 'container', 'storage'],

            # Furniture
            'couch': ['sofa', 'couch', 'settee'],
            'sofa': ['sofa', 'couch', 'settee'],
            'dresser': ['dresser', 'bureau', 'chest', 'drawer'],

            # Appliances
            'fridge': ['refrigerator', 'fridge', 'icebox'],
            'refrigerator': ['refrigerator', 'fridge'],
            'stove': ['stove', 'oven', 'range', 'cooktop'],
            'oven': ['oven', 'stove', 'range'],

            # Mail/outdoor
            'mailbox': ['mailbox', 'mail', 'letterbox', 'box', 'post'],
            'mail': ['mailbox', 'mail', 'letterbox', 'letter'],

            # Laundry
            'hamper': ['hamper', 'basket', 'laundry', 'bin'],
            'washer': ['washer', 'washing_machine', 'laundry_machine', 'machine'],
            'dryer': ['dryer', 'drying_machine', 'machine'],

            # Outdoor
            'garden': ['garden', 'yard', 'lawn', 'outdoor', 'plant', 'grass'],
            'driveway': ['driveway', 'drive', 'path', 'pavement', 'garage'],
            'yard': ['yard', 'garden', 'lawn', 'outdoor'],
        }

        if normalized in semantic_mappings:
            for synonym in semantic_mappings[normalized]:
                if synonym in self.object_index:
                    candidates = self.object_index[synonym]
                    if candidates:
                        return candidates[0]

                # Also try fuzzy matching on synonyms
                for key in self.object_index.keys():
                    if synonym in key or key in synonym:
                        candidates = self.object_index[key]
                        if candidates:
                            return candidates[0]

        # Level 4: Category expansion - try to find any related category
        # For example, if looking for "hamper", try any "basket" or "container"
        category_keywords = normalized.split('_')
        for keyword in category_keywords:
            if len(keyword) > 3:  # Ignore short words
                for key in self.object_index.keys():
                    if keyword in key:
                        candidates = self.object_index[key]
                        if candidates:
                            return candidates[0]

        return None

    def resolve_room(self, room_name: str) -> Optional[SemanticLocation]:
        """
        Resolve room name to SemanticLocation with robust fallback strategies.

        Resolution Strategy:
        1. Exact match in room index
        2. Fuzzy match in room index
        3. Try to infer room from object clusters
        4. Scene-appropriate spatial fallback (only for known room types)

        Args:
            room_name: Room name (e.g., "kitchen", "living room")

        Returns:
            SemanticLocation if found, None otherwise
        """
        normalized = self._normalize_name(room_name)

        # Level 1: Exact match
        if normalized in self.room_index:
            return self.room_index[normalized]

        # Level 2: Fuzzy matching
        for key in self.room_index.keys():
            if normalized in key or key in normalized:
                return self.room_index[key]

        # Level 3: Try to infer room from related objects even if not in room_index
        room_indicators = {
            'kitchen': ['refrigerator', 'stove', 'oven', 'sink', 'dishwasher', 'microwave', 'counter', 'cabinet'],
            'bedroom': ['bed', 'nightstand', 'dresser', 'wardrobe', 'closet'],
            'living_room': ['sofa', 'armchair', 'coffee_table', 'television', 'tv', 'couch'],
            'dining_room': ['dining_table', 'dining_chair', 'table'],
            'bathroom': ['toilet', 'bathtub', 'shower', 'bathroom_sink', 'sink'],
            'office': ['desk', 'office_chair', 'bookshelf', 'filing_cabinet', 'computer'],
            'hallway': ['hall', 'corridor', 'door', 'entrance'],
            'garage': ['garage', 'car', 'tool', 'workbench'],
        }

        # Try alternative names for the room
        room_aliases = {
            'living_room': ['living_room', 'livingroom', 'lounge', 'sitting_room'],
            'dining_room': ['dining_room', 'diningroom', 'dining'],
            'bathroom': ['bathroom', 'bath', 'restroom', 'washroom'],
            'kitchen': ['kitchen', 'galley'],
            'bedroom': ['bedroom', 'bed_room', 'chamber'],
            'hallway': ['hallway', 'hall', 'corridor', 'entrance'],
            'garage': ['garage', 'carport'],
        }

        # Try to find room by checking aliases
        for canonical_name, aliases in room_aliases.items():
            if normalized in aliases:
                # Try to build this room from objects
                if canonical_name in room_indicators:
                    room_objects = []
                    for obj in self.scene_data.objects:
                        if obj.category and any(ind in obj.category.lower() for ind in room_indicators[canonical_name]):
                            room_objects.append(obj)

                    if len(room_objects) >= 1:
                        positions = np.array([obj.position_2d for obj in room_objects])
                        centroid = np.mean(positions, axis=0)

                        # Compute bounding box
                        x_min, y_min = np.min(positions, axis=0)
                        x_max, y_max = np.max(positions, axis=0)
                        padding = 1.0
                        bbox = (x_min - padding, y_min - padding, x_max + padding, y_max + padding)

                        return SemanticLocation(
                            name=normalized,
                            location_type='room',
                            position_2d=centroid,
                            bounding_box=bbox,
                            confidence=min(1.0, len(room_objects) / 2.0),  # Higher confidence with more objects
                            metadata={'object_count': len(room_objects), 'indicators': room_indicators[canonical_name], 'inferred': True}
                        )

        # Level 4: Fallback to scene center ONLY for indoor room types that should exist
        # Only use this for rooms that are expected to exist in any indoor scene
        # This prevents creating nonsensical locations for outdoor spaces
        if normalized in ['kitchen', 'hall', 'hallway', 'entrance', 'living_room', 'livingroom']:
            # Use a central position (median is more robust than mean)
            all_positions = np.array([obj.position_2d for obj in self.scene_data.objects])
            center = np.median(all_positions, axis=0)

            return SemanticLocation(
                name=normalized,
                location_type='room',
                position_2d=center,
                confidence=0.5,  # Medium confidence - likely to be connected but uncertain
                metadata={'inferred': True, 'source': 'scene_median', 'note': 'Generic fallback for common room type'}
            )

        # Level 5: Return None for truly unresolvable locations (outdoor, scene-inappropriate, etc.)
        # This is better than returning a misleading position
        return None

    def get_location(self, semantic_name: str, location_type: Optional[str] = None) -> Optional[SemanticLocation]:
        """
        Get location for semantic name (room or object).

        Args:
            semantic_name: Semantic name (e.g., "kitchen", "refrigerator")
            location_type: Optional type hint ("room", "object", "auto")

        Returns:
            SemanticLocation if found, None otherwise
        """
        # Check cache
        cache_key = f"{semantic_name}:{location_type}"
        if cache_key in self.location_cache:
            return self.location_cache[cache_key]

        result = None

        if location_type == 'room' or location_type is None:
            # Try room first
            room_loc = self.resolve_room(semantic_name)
            if room_loc:
                result = room_loc

        if result is None and (location_type == 'object' or location_type is None):
            # Try object
            obj = self.resolve_object(semantic_name)
            if obj:
                result = SemanticLocation(
                    name=obj.name,
                    location_type='object',
                    position_2d=obj.position_2d,
                    confidence=1.0,
                    metadata={'category': obj.category, 'full_name': obj.name}
                )

        # Cache result
        if result:
            self.location_cache[cache_key] = result

        return result

    def get_multiple_locations(self, semantic_names: List[str]) -> List[Optional[SemanticLocation]]:
        """
        Get locations for multiple semantic names.

        Args:
            semantic_names: List of semantic names

        Returns:
            List of SemanticLocation (None for unresolved names)
        """
        return [self.get_location(name) for name in semantic_names]

    def get_waypoint_coordinates(self, waypoint_names: List[str]) -> List[Tuple[float, float]]:
        """
        Convert waypoint names to (x, y) coordinates.

        Args:
            waypoint_names: List of semantic waypoint names

        Returns:
            List of (x, y) tuples (skips unresolved names)
        """
        coords = []
        for name in waypoint_names:
            loc = self.get_location(name)
            if loc:
                coords.append((float(loc.position_2d[0]), float(loc.position_2d[1])))
        return coords

    def query_objects_by_category(self, category: str, limit: Optional[int] = None) -> List[ObjectInfo]:
        """
        Query objects by category.

        Args:
            category: Object category (e.g., "chair", "table")
            limit: Optional limit on number of results

        Returns:
            List of ObjectInfo
        """
        normalized = self._normalize_name(category)

        if normalized in self.category_index:
            results = self.category_index[normalized]
            if limit:
                return results[:limit]
            return results

        return []

    def get_object_positions_dict(self) -> Dict[str, Tuple[float, float]]:
        """
        Get dictionary of all object names to (x, y) positions.

        Returns:
            Dictionary mapping object names to coordinates
        """
        return {
            obj.name: (float(obj.position_2d[0]), float(obj.position_2d[1]))
            for obj in self.scene_data.objects
        }

    def get_room_positions_dict(self) -> Dict[str, Tuple[float, float]]:
        """
        Get dictionary of room names to (x, y) positions.

        Returns:
            Dictionary mapping room names to coordinates
        """
        return {
            name: (float(loc.position_2d[0]), float(loc.position_2d[1]))
            for name, loc in self.room_index.items()
        }

    def get_statistics(self) -> Dict:
        """Get statistics about the semantic mapping"""
        return {
            'scene_name': self.scene_data.scene_name,
            'total_objects': len(self.scene_data.objects),
            'unique_categories': len(self.scene_data.categories),
            'identified_rooms': len(self.room_index),
            'object_index_keys': len(self.object_index),
            'categories': sorted(list(self.scene_data.categories)),
            'rooms': sorted(list(self.room_index.keys())),
        }


# Convenience functions
def create_mapper(scene_dir: str) -> SemanticLocationMapper:
    """
    Create a semantic location mapper for a B1K scene.

    Args:
        scene_dir: Path to B1K scene directory

    Returns:
        SemanticLocationMapper instance
    """
    return SemanticLocationMapper(scene_dir)


def resolve_bddl_waypoints(
    scene_dir: str,
    waypoint_names: List[str]
) -> List[Tuple[float, float]]:
    """
    Resolve BDDL waypoint names to coordinates.

    Args:
        scene_dir: Path to B1K scene directory
        waypoint_names: List of semantic waypoint names

    Returns:
        List of (x, y) coordinates

    Example:
        >>> coords = resolve_bddl_waypoints(
        ...     '/datasets/behavior-1k-assets/scenes/Beechwood_1_int',
        ...     ['kitchen', 'refrigerator', 'coffee_table']
        ... )
        >>> print(coords)
        [(5.3, 2.1), (4.8, 1.5), (7.2, 5.6)]
    """
    mapper = create_mapper(scene_dir)
    return mapper.get_waypoint_coordinates(waypoint_names)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Semantic Location Mapper for B1K")
    parser.add_argument(
        "scene_dir",
        type=str,
        help="Path to B1K scene directory"
    )
    parser.add_argument(
        "--query",
        type=str,
        nargs="+",
        help="Query semantic location names"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show statistics"
    )

    args = parser.parse_args()

    print(f"Creating semantic location mapper for: {args.scene_dir}")
    mapper = create_mapper(args.scene_dir)

    # Show statistics
    if args.stats or not args.query:
        print("\n" + "="*70)
        print("SCENE STATISTICS")
        print("="*70)

        stats = mapper.get_statistics()
        print(f"Scene: {stats['scene_name']}")
        print(f"Total objects: {stats['total_objects']}")
        print(f"Unique categories: {stats['unique_categories']}")
        print(f"Identified rooms: {stats['identified_rooms']}")

        print(f"\nCategories:")
        for cat in stats['categories'][:20]:  # Show first 20
            count = len(mapper.category_index.get(cat, []))
            print(f"  - {cat}: {count}")
        if len(stats['categories']) > 20:
            print(f"  ... and {len(stats['categories']) - 20} more")

        print(f"\nIdentified rooms:")
        for room in stats['rooms']:
            loc = mapper.room_index[room]
            print(f"  - {room}: ({loc.position_2d[0]:.2f}, {loc.position_2d[1]:.2f}) "
                  f"[confidence: {loc.confidence:.2f}]")

    # Query locations
    if args.query:
        print("\n" + "="*70)
        print("LOCATION QUERIES")
        print("="*70)

        for query in args.query:
            print(f"\nQuery: '{query}'")
            loc = mapper.get_location(query)

            if loc:
                print(f"  ✓ Found: {loc.name}")
                print(f"  - Type: {loc.location_type}")
                print(f"  - Position: ({loc.position_2d[0]:.2f}, {loc.position_2d[1]:.2f})")
                print(f"  - Confidence: {loc.confidence:.2f}")
                if loc.metadata:
                    print(f"  - Metadata: {loc.metadata}")
            else:
                print(f"  ✗ Not found")

                # Suggest similar matches
                print(f"  Suggestions:")
                normalized = mapper._normalize_name(query)
                suggestions = []

                for key in mapper.object_index.keys():
                    if normalized in key or key in normalized:
                        suggestions.append(key)

                for key in mapper.room_index.keys():
                    if normalized in key or key in normalized:
                        suggestions.append(key)

                if suggestions:
                    for sug in suggestions[:5]:
                        print(f"    - {sug}")
                else:
                    print(f"    (no similar names found)")

    print("\n" + "="*70)
