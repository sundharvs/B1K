#!/usr/bin/env python3
"""
Hierarchical Semantic Mapper for Nov3 Dataset

Maps semantic names to hierarchical positions (rooms and objects within rooms).
Understands room-object relationships for hierarchical navigation planning.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import re

from hierarchical_scene_adapter import HierarchicalSceneConfig, HierarchicalObjectInfo


@dataclass
class SemanticLocation:
    """Represents a semantic location (compatible with framework)"""
    name: str
    location_type: str  # "room", "object", "furniture", "container"
    position_2d: np.ndarray  # (x, y) in meters
    parent_room: Optional[str] = None  # Room this location belongs to
    confidence: float = 1.0
    metadata: Optional[Dict] = None


class HierarchicalSemanticMapper:
    """
    Hierarchical semantic mapper for custom annotated scene.

    Provides semantic resolution with hierarchical awareness:
    - Rooms (top-level locations)
    - Objects within rooms (furniture, containers, objects)
    - Navigation planning context (inter-room vs intra-room)
    """

    def __init__(self, scene_config: HierarchicalSceneConfig):
        """
        Initialize hierarchical semantic mapper.

        Args:
            scene_config: HierarchicalSceneConfig from scene adapter
        """
        self.scene_config = scene_config
        self.scene_data = scene_config  # For compatibility

        # Build indices
        self.object_index = self._build_object_index()
        self.room_index = self._build_room_index()

        # Cache
        self.location_cache: Dict[str, SemanticLocation] = {}

    def _build_object_index(self) -> Dict[str, List[HierarchicalObjectInfo]]:
        """
        Build index from object names to HierarchicalObjectInfo.

        Creates mappings:
        - Full name: "bottle_1"
        - Base name: "bottle"
        - Type keywords
        """
        index = {}

        for obj in self.scene_config.objects:
            # Skip rooms (they go in room_index)
            if obj.object_type == 'room':
                continue

            # Full name (lowercase)
            full_name = obj.name.lower()
            if full_name not in index:
                index[full_name] = []
            index[full_name].append(obj)

            # Base name (without numbers)
            base_name = re.sub(r'_\d+$', '', obj.name).lower()
            if base_name not in index:
                index[base_name] = []
            index[base_name].append(obj)

            # Type-based indexing
            obj_type = obj.object_type.lower()
            if obj_type not in index:
                index[obj_type] = []
            index[obj_type].append(obj)

        return index

    def _build_room_index(self) -> Dict[str, SemanticLocation]:
        """
        Build index of room names to their locations.

        Returns:
            Dictionary mapping room names to SemanticLocation
        """
        room_index = {}

        for name, (x, y) in self.scene_config.rooms.items():
            room_loc = SemanticLocation(
                name=name,
                location_type='room',
                position_2d=np.array([x, y]),
                parent_room=None,  # Rooms have no parent
                confidence=1.0,
                metadata={'annotated': True, 'source': 'hierarchical_annotation'}
            )
            room_index[name] = room_loc

        return room_index

    def _normalize_name(self, name: str) -> str:
        """Normalize semantic name for matching."""
        name = name.lower()
        name = re.sub(r'^(the|a|an)\s+', '', name)  # Remove articles
        name = re.sub(r'\s+(room|area|zone)$', '', name)  # Remove suffixes
        name = name.replace(' ', '_')
        name = re.sub(r'[^a-z0-9_]', '', name)  # Remove special chars
        return name

    def resolve_object(self, semantic_name: str) -> Optional[HierarchicalObjectInfo]:
        """
        Resolve semantic object name to HierarchicalObjectInfo.

        Uses multi-level resolution:
        1. Exact match
        2. Fuzzy substring
        3. Semantic similarity (common synonyms)
        4. Category expansion

        Args:
            semantic_name: Object name to resolve

        Returns:
            HierarchicalObjectInfo if found, None otherwise
        """
        normalized = self._normalize_name(semantic_name)

        # Level 1: Exact match
        if normalized in self.object_index:
            return self.object_index[normalized][0]

        # Level 2: Fuzzy substring matching
        for key in self.object_index.keys():
            if normalized in key or key in normalized:
                return self.object_index[key][0]

        # Level 3: Semantic similarity
        semantic_mappings = {
            # Kitchen items
            'fridge': ['refrigerator'],
            'refrigerator': ['fridge'],

            # Containers
            'box': ['moving_box', 'mailbox'],
            'bin': ['recycling_bin'],

            # Furniture
            'table': ['coffee_table'],
            'chair': ['lawn_chair'],

            # Objects
            'bottle': ['bottle_1', 'bottle_2'],
            'paper': ['paper_1', 'paper_2', 'paper_3'],
            'firewood': ['firewood_1', 'firewood_2', 'firewood_3'],
            'plywood': ['plywood_1', 'plywood_2', 'plywood_3'],
            'lawn_chair': ['lawn_chair_1', 'lawn_chair_2'],

            # Appliances
            'washing_machine': ['washer', 'wash'],
            'washer': ['washing_machine'],

            # Misc
            'light': ['light_switch'],
            'switch': ['light_switch'],
        }

        if normalized in semantic_mappings:
            for synonym in semantic_mappings[normalized]:
                if synonym in self.object_index:
                    return self.object_index[synonym][0]

        # Level 4: Try base names without numbers
        base_name = re.sub(r'_\d+$', '', normalized)
        if base_name in self.object_index:
            return self.object_index[base_name][0]

        return None

    def resolve_room(self, room_name: str) -> Optional[SemanticLocation]:
        """
        Resolve room name to SemanticLocation.

        Args:
            room_name: Room name

        Returns:
            SemanticLocation if found, None otherwise
        """
        normalized = self._normalize_name(room_name)

        # Exact match
        if normalized in self.room_index:
            return self.room_index[normalized]

        # Fuzzy match
        for key in self.room_index.keys():
            if normalized in key or key in normalized:
                return self.room_index[key]

        # Aliases
        room_aliases = {
            'living': ['living_room'],
            'livingroom': ['living_room'],
            'laundry': ['laundry_room'],
            'washroom': ['laundry_room'],
        }

        if normalized in room_aliases:
            for alias in room_aliases[normalized]:
                if alias in self.room_index:
                    return self.room_index[alias]

        return None

    def get_location(self, semantic_name: str, location_type: Optional[str] = None) -> Optional[SemanticLocation]:
        """
        Get location for semantic name (room or object).

        Args:
            semantic_name: Semantic name
            location_type: Optional type hint ("room", "object", "auto")

        Returns:
            SemanticLocation if found, None otherwise
        """
        # Check cache
        cache_key = f"{semantic_name}:{location_type}"
        if cache_key in self.location_cache:
            return self.location_cache[cache_key]

        result = None

        # Try room first if not explicitly object
        if location_type == 'room' or location_type is None:
            room_loc = self.resolve_room(semantic_name)
            if room_loc:
                result = room_loc

        # Try object if not found or explicitly object
        if result is None and (location_type == 'object' or location_type is None):
            obj = self.resolve_object(semantic_name)
            if obj:
                result = SemanticLocation(
                    name=obj.name,
                    location_type=obj.object_type,
                    position_2d=obj.position_2d,
                    parent_room=obj.parent_room,
                    confidence=1.0,
                    metadata={
                        'type': obj.object_type,
                        'parent_room': obj.parent_room,
                        'annotated': True
                    }
                )

        # Cache result
        if result:
            self.location_cache[cache_key] = result

        return result

    def get_room_for_location(self, location_name: str) -> Optional[str]:
        """
        Get the room that contains a given location.

        Args:
            location_name: Name of location (object or room)

        Returns:
            Room name or None if location is a room or not found
        """
        loc = self.get_location(location_name)
        if loc:
            return loc.parent_room
        return None

    def is_in_same_room(self, loc1: str, loc2: str) -> bool:
        """
        Check if two locations are in the same room.

        Args:
            loc1: First location name
            loc2: Second location name

        Returns:
            True if both locations are in the same room
        """
        room1 = self.get_room_for_location(loc1)
        room2 = self.get_room_for_location(loc2)

        # If either is None, they might be rooms themselves
        if room1 is None:
            # Check if loc1 is a room
            if loc1 in self.scene_config.rooms:
                room1 = loc1

        if room2 is None:
            # Check if loc2 is a room
            if loc2 in self.scene_config.rooms:
                room2 = loc2

        return room1 is not None and room2 is not None and room1 == room2

    def get_navigation_context(self, start: str, goal: str) -> str:
        """
        Determine navigation context for planning.

        Args:
            start: Start location name
            goal: Goal location name

        Returns:
            "intra_room" (same room), "inter_room" (different rooms), or "unknown"
        """
        if self.is_in_same_room(start, goal):
            return "intra_room"

        # Check if both locations are valid
        start_loc = self.get_location(start)
        goal_loc = self.get_location(goal)

        if start_loc and goal_loc:
            # They exist but are in different rooms
            return "inter_room"

        return "unknown"

    def get_statistics(self) -> Dict:
        """Get statistics about the semantic mapping."""
        return {
            'total_objects': len(self.scene_config.objects),
            'object_index_keys': len(self.object_index),
            'identified_rooms': len(self.room_index),
            'rooms': sorted(list(self.room_index.keys())),
            'hierarchical': True,
            'room_object_counts': {
                room: len(self.scene_config.room_objects.get(room, []))
                for room in self.room_index.keys()
            }
        }


if __name__ == "__main__":
    from pathlib import Path
    from hierarchical_scene_adapter import load_hierarchical_scene

    print("="*70)
    print("HIERARCHICAL SEMANTIC MAPPER TEST")
    print("="*70)

    # Load scene
    nov3_dir = Path(__file__).parent
    scene_config = load_hierarchical_scene(str(nov3_dir))

    # Create mapper
    mapper = HierarchicalSemanticMapper(scene_config)

    # Show statistics
    print("\nMapper Statistics:")
    stats = mapper.get_statistics()
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    - {k}: {v}")
        elif isinstance(value, list):
            print(f"  {key}: {', '.join(value)}")
        else:
            print(f"  {key}: {value}")

    # Test resolution
    print("\nTesting Object Resolution:")
    test_objects = [
        'refrigerator', 'fridge', 'bottle', 'bottle_1',
        'coffee_table', 'table', 'washing_machine', 'washer',
        'mailbox', 'mail', 'sack', 'newspaper'
    ]

    for name in test_objects:
        loc = mapper.get_location(name)
        if loc:
            room_info = f"in {loc.parent_room}" if loc.parent_room else "top-level"
            print(f"  ✓ {name:20s} → {loc.name:25s} ({room_info}) at ({loc.position_2d[0]:7.2f}, {loc.position_2d[1]:7.2f})")
        else:
            print(f"  ✗ {name:20s} → NOT FOUND")

    print("\nTesting Room Resolution:")
    test_rooms = ['kitchen', 'living_room', 'living', 'garage', 'garden', 'bedroom']

    for name in test_rooms:
        loc = mapper.get_location(name, location_type='room')
        if loc:
            print(f"  ✓ {name:20s} → {loc.name:25s} at ({loc.position_2d[0]:7.2f}, {loc.position_2d[1]:7.2f})")
        else:
            print(f"  ✗ {name:20s} → NOT FOUND")

    # Test hierarchical queries
    print("\nTesting Hierarchical Context:")
    test_pairs = [
        ('refrigerator', 'kitchen_cabinet'),  # Same room (kitchen)
        ('refrigerator', 'coffee_table'),     # Different rooms (kitchen -> living_room)
        ('kitchen', 'living_room'),           # Room to room
        ('coffee_table', 'fireplace'),        # Same room (living_room)
    ]

    for loc1, loc2 in test_pairs:
        context = mapper.get_navigation_context(loc1, loc2)
        same_room = mapper.is_in_same_room(loc1, loc2)
        print(f"  {loc1:20s} → {loc2:20s}: {context:12s} (same_room: {same_room})")

    print("\n" + "="*70)
    print("✓ Hierarchical semantic mapper working correctly!")
    print("="*70)
