"""
Custom Natural Language Task Parser

Parses natural language task descriptions to extract waypoints.
"""

import sys
from pathlib import Path
from typing import List

# Add parent directory to path for bddl imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from bddl_nl_task_parser import NavigationTask, Waypoint
from custom_semantic_mapper import CustomSemanticMapper


class CustomNLTaskParser:
    """
    Parser for custom natural language tasks.

    Extracts waypoints from natural language descriptions.
    """

    def __init__(self, semantic_mapper: CustomSemanticMapper):
        """
        Initialize task parser.

        Args:
            semantic_mapper: CustomSemanticMapper for object/room lookup
        """
        self.mapper = semantic_mapper

        # All known objects and rooms
        self.known_objects = set(obj.name.lower() for obj in semantic_mapper.scene_config.objects)
        self.known_rooms = set(semantic_mapper.room_index.keys())

    def parse_task(self, task_text: str) -> NavigationTask:
        """
        Parse natural language task description.

        Extracts mentions of objects and rooms and creates waypoint sequence.

        Args:
            task_text: Natural language task description

        Returns:
            NavigationTask with extracted waypoints
        """
        # Extract all possible object/room mentions
        waypoint_candidates = self._extract_waypoint_candidates(task_text)

        # Create waypoints
        waypoints = []
        for i, name in enumerate(waypoint_candidates):
            wp_type = 'room' if name in self.known_rooms else 'object'
            waypoints.append(Waypoint(
                type=wp_type,
                name=name,
                action='navigate'
            ))

        # Infer task name from first 50 chars
        task_name = task_text[:50].strip()
        if len(task_text) > 50:
            task_name += "..."

        return NavigationTask(
            task_name=task_name,
            description=task_text,
            steps=[task_text],  # Single step for simplicity
            waypoints=waypoints
        )

    def _extract_waypoint_candidates(self, text: str) -> List[str]:
        """
        Extract potential waypoint mentions from text.

        Looks for:
        - Exact object names (e.g., "refrigerator", "coffee_table")
        - Room names (e.g., "kitchen", "living room")
        - Common variants (e.g., "fridge" → "refrigerator")

        Args:
            text: Task description text

        Returns:
            List of waypoint names in order of appearance
        """
        text_lower = text.lower()
        found_waypoints = []
        seen_positions = set()  # Track (name, position) to avoid duplicates

        # Search for all known objects and rooms
        all_names = list(self.known_objects) + list(self.known_rooms)

        # Also add common synonyms
        synonyms = {
            'fridge': 'refrigerator',
            'washer': 'washing_machine',
            'living room': 'living_room',
            'laundry room': 'laundry_room',
            'counter': 'kitchen_counter',
            'countertop': 'kitchen_counter',
            'table': 'coffee_table',
            'cabinet': 'kitchen_cabinet',
        }

        # Find all matches with positions
        matches = []

        for name in all_names:
            # Try exact name
            search_name = name.replace('_', ' ')  # "coffee_table" → "coffee table"
            pos = text_lower.find(search_name)
            if pos != -1:
                matches.append((pos, name))

        # Find synonym matches
        for synonym, canonical in synonyms.items():
            pos = text_lower.find(synonym)
            if pos != -1:
                matches.append((pos, canonical))

        # Sort by position (order of appearance)
        matches.sort(key=lambda x: x[0])

        # Extract unique waypoints in order
        for pos, name in matches:
            if (name, pos) not in seen_positions:
                found_waypoints.append(name)
                seen_positions.add((name, pos))

        return found_waypoints


if __name__ == "__main__":
    from custom_scene_adapter import load_custom_scene

    print("="*70)
    print("CUSTOM NL TASK PARSER TEST")
    print("="*70)

    # Load scene
    nov3_dir = Path(__file__).parent
    scene_config = load_custom_scene(str(nov3_dir))
    semantic_mapper = CustomSemanticMapper(scene_config)

    # Create parser
    parser = CustomNLTaskParser(semantic_mapper)

    # Test tasks
    test_tasks = [
        "Take both bottles out of the fridge in the kitchen and put them on the coffee table",
        "Go to the garage, take items from the car, bring them to the kitchen",
        "Pick up all the pieces of paper and put them into the recycling bin"
    ]

    for i, task_text in enumerate(test_tasks, 1):
        print(f"\nTest {i}: {task_text[:60]}...")

        task = parser.parse_task(task_text)

        print(f"  Waypoints: {[wp.name for wp in task.waypoints]}")
        print(f"  Count: {len(task.waypoints)}")

    print("\n" + "="*70)
    print("✓ Parser test complete!")
    print("="*70)
