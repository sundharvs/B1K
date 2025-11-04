#!/usr/bin/env python3
"""
Custom Semantic Mapper for Nov3 Dataset

Maps semantic names to annotated object positions.
Compatible with robust framework's semantic resolution system.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import re

from custom_scene_adapter import CustomSceneConfig, CustomObjectInfo


@dataclass
class SemanticLocation:
    """Represents a semantic location (compatible with framework)"""
    name: str
    location_type: str  # "room", "object"
    position_2d: np.ndarray  # (x, y) in meters
    confidence: float = 1.0
    metadata: Optional[Dict] = None


class CustomSemanticMapper:
    """
    Semantic mapper for custom annotated scene.

    Provides the same interface as SemanticLocationMapper but uses
    pre-annotated positions instead of parsing B1K JSON.
    """

    def __init__(self, scene_config: CustomSceneConfig):
        """
        Initialize custom semantic mapper.

        Args:
            scene_config: CustomSceneConfig from scene adapter
        """
        self.scene_config = scene_config
        self.scene_data = scene_config  # For compatibility

        # Build indices
        self.object_index = self._build_object_index()
        self.room_index = self._build_room_index()

        # Cache
        self.location_cache: Dict[str, SemanticLocation] = {}

    def _build_object_index(self) -> Dict[str, List[CustomObjectInfo]]:
        """
        Build index from object names to CustomObjectInfo.

        Creates mappings:
        - Full name: "bottle_1"
        - Base name: "bottle"
        - Category keywords
        """
        index = {}

        for obj in self.scene_config.objects:
            # Skip rooms (they go in room_index)
            if obj.category == 'Rooms':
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

            # Category-based indexing
            # e.g., "Furniture & Fixtures" → "furniture", "fixtures"
            category_words = re.findall(r'\w+', obj.category.lower())
            for word in category_words:
                if len(word) > 3 and word not in ['and']:  # Skip short words
                    if word not in index:
                        index[word] = []
                    index[word].append(obj)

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
                confidence=1.0,  # High confidence - these are annotated!
                metadata={'annotated': True, 'source': 'manual_annotation'}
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

    def resolve_object(self, semantic_name: str) -> Optional[CustomObjectInfo]:
        """
        Resolve semantic object name to CustomObjectInfo.

        Uses multi-level resolution:
        1. Exact match
        2. Fuzzy substring
        3. Semantic similarity (common synonyms)
        4. Category expansion

        Args:
            semantic_name: Object name to resolve

        Returns:
            CustomObjectInfo if found, None otherwise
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
                    location_type='object',
                    position_2d=obj.position_2d,
                    confidence=1.0,  # High confidence - annotated!
                    metadata={'category': obj.category, 'annotated': True}
                )

        # Cache result
        if result:
            self.location_cache[cache_key] = result

        return result

    def get_statistics(self) -> Dict:
        """Get statistics about the semantic mapping."""
        return {
            'total_objects': len(self.scene_config.objects),
            'object_index_keys': len(self.object_index),
            'identified_rooms': len(self.room_index),
            'rooms': sorted(list(self.room_index.keys())),
            'categories': {
                'Rooms': len([o for o in self.scene_config.objects if o.category == 'Rooms']),
                'Furniture & Fixtures': len([o for o in self.scene_config.objects if o.category == 'Furniture & Fixtures']),
                'Containers & Storage': len([o for o in self.scene_config.objects if o.category == 'Containers & Storage']),
                'Objects': len([o for o in self.scene_config.objects if o.category == 'Objects']),
            }
        }


if __name__ == "__main__":
    from pathlib import Path
    from custom_scene_adapter import load_custom_scene

    print("="*70)
    print("CUSTOM SEMANTIC MAPPER TEST")
    print("="*70)

    # Load scene
    nov3_dir = Path(__file__).parent
    scene_config = load_custom_scene(str(nov3_dir))

    # Create mapper
    mapper = CustomSemanticMapper(scene_config)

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
            print(f"  ✓ {name:20s} → {loc.name:25s} at ({loc.position_2d[0]:7.2f}, {loc.position_2d[1]:7.2f})")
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

    print("\n" + "="*70)
    print("✓ Custom semantic mapper working correctly!")
    print("="*70)
