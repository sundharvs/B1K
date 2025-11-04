#!/usr/bin/env python3
"""
BDDL NL Task Parser

Parses BDDL natural language task descriptions to extract navigation requirements.
Converts semantic task descriptions into structured planning tasks with waypoints.
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from pathlib import Path


@dataclass
class Waypoint:
    """Represents a navigation waypoint."""
    type: str  # 'room', 'object', 'position'
    name: str  # Room name or object name
    object_id: Optional[int] = None  # For specific object instances
    action: Optional[str] = None  # 'approach', 'grasp', 'place', etc.
    constraints: Dict = field(default_factory=dict)


@dataclass
class NavigationTask:
    """Structured representation of a navigation task."""
    task_name: str
    description: str
    steps: List[str]
    waypoints: List[Waypoint]
    constraints: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)


class BDDLNLTaskParser:
    """Parser for BDDL natural language task descriptions."""

    # Keywords for identifying rooms
    ROOM_KEYWORDS = [
        'kitchen', 'living_room', 'living room', 'bedroom', 'bathroom',
        'dining_room', 'dining room', 'garage', 'garden', 'corridor',
        'utility_room', 'utility room', 'office', 'closet', 'hallway',
        'basement', 'attic', 'patio', 'balcony', 'laundry_room'
    ]

    # Keywords for navigation actions
    NAVIGATION_VERBS = [
        'go', 'navigate', 'move', 'travel', 'walk', 'proceed',
        'head', 'return', 'come back'
    ]

    # Keywords for object interaction
    INTERACTION_VERBS = [
        'approach', 'grasp', 'pick', 'take', 'place', 'put',
        'open', 'close', 'get', 'fetch', 'bring', 'carry'
    ]

    def __init__(self):
        """Initialize parser."""
        self.room_pattern = re.compile(
            r'\b(' + '|'.join(self.ROOM_KEYWORDS) + r')\b',
            re.IGNORECASE
        )

    def parse_task(self, task_data: Dict) -> NavigationTask:
        """
        Parse BDDL NL task from dictionary.

        Args:
            task_data: Dictionary with 'task_name', 'steps', 'description'

        Returns:
            NavigationTask object
        """
        task_name = task_data.get('task_name', 'unnamed_task')
        steps = task_data.get('steps', [])
        description = task_data.get('description', '')

        # Extract waypoints from steps
        waypoints = self.extract_waypoints(steps)

        # Extract constraints
        constraints = self.extract_constraints(steps)

        # Add metadata
        metadata = {
            'num_steps': len(steps),
            'num_waypoints': len(waypoints),
            'has_multi_room': self._has_multiple_rooms(waypoints)
        }

        return NavigationTask(
            task_name=task_name,
            description=description,
            steps=steps,
            waypoints=waypoints,
            constraints=constraints,
            metadata=metadata
        )

    def parse_task_from_file(self, filepath: str) -> NavigationTask:
        """
        Parse BDDL NL task from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            NavigationTask object
        """
        with open(filepath, 'r') as f:
            task_data = json.load(f)
        return self.parse_task(task_data)

    def extract_waypoints(self, steps: List[str]) -> List[Waypoint]:
        """
        Extract navigation waypoints from step descriptions.

        Args:
            steps: List of step descriptions

        Returns:
            List of Waypoint objects
        """
        waypoints = []

        for step in steps:
            step_lower = step.lower()

            # Check for room navigation
            if any(verb in step_lower for verb in self.NAVIGATION_VERBS):
                rooms = self.room_pattern.findall(step_lower)
                for room in rooms:
                    waypoints.append(Waypoint(
                        type='room',
                        name=room.replace(' ', '_'),
                        action='navigate'
                    ))

            # Check for object approach
            if 'approach' in step_lower:
                obj_name = self._extract_object_name(step)
                if obj_name:
                    obj_id = self._extract_object_id(obj_name)
                    obj_base = obj_name.rstrip('0123456789')
                    waypoints.append(Waypoint(
                        type='object',
                        name=obj_base,
                        object_id=obj_id,
                        action='approach'
                    ))

            # Check for grasping (location where grasp happens)
            if 'grasp' in step_lower or 'pick' in step_lower:
                obj_name = self._extract_object_name(step)
                if obj_name:
                    # The location is typically mentioned as "from the X"
                    from_match = re.search(r'from the (\w+\d*)', step_lower)
                    if from_match:
                        container = from_match.group(1)
                        obj_id = self._extract_object_id(container)
                        obj_base = container.rstrip('0123456789')
                        # Already have this as approach waypoint, just update action
                        if waypoints and waypoints[-1].name == obj_base:
                            waypoints[-1].action = 'grasp_from'

            # Check for placing (destination)
            if 'place' in step_lower or 'put' in step_lower:
                # Extract destination
                dest_match = re.search(r'(?:on top of|inside|next to) the (\w+\d*)', step_lower)
                if dest_match:
                    dest_name = dest_match.group(1)
                    obj_id = self._extract_object_id(dest_name)
                    obj_base = dest_name.rstrip('0123456789')
                    waypoints.append(Waypoint(
                        type='object',
                        name=obj_base,
                        object_id=obj_id,
                        action='place_at'
                    ))

        # Remove duplicate consecutive waypoints
        waypoints = self._deduplicate_waypoints(waypoints)

        return waypoints

    def extract_constraints(self, steps: List[str]) -> Dict:
        """
        Extract task constraints from steps.

        Args:
            steps: List of step descriptions

        Returns:
            Dictionary of constraints
        """
        constraints = {
            'visit_order': True,  # Default: must visit in order
            'min_distance_to_waypoint': 0.5,  # meters
            'max_distance_to_waypoint': 2.0,  # meters
            'avoid_objects': [],
            'temporal_constraints': []
        }

        # Check for ordering keywords
        order_keywords = ['then', 'next', 'after', 'finally', 'first']
        has_ordering = any(
            any(keyword in step.lower() for keyword in order_keywords)
            for step in steps
        )
        constraints['visit_order'] = has_ordering

        return constraints

    def _extract_object_name(self, step: str) -> Optional[str]:
        """Extract object name from step description."""
        # Look for patterns like "the <object_name>" or "approach the <object>"
        patterns = [
            r'the (\w+\d+)',  # "the refrigerator1"
            r'approach (\w+)',  # "approach refrigerator"
            r'(?:grasp|pick|take) (?:the )?(\w+)',  # "grasp the bottle"
        ]

        for pattern in patterns:
            match = re.search(pattern, step.lower())
            if match:
                return match.group(1)

        return None

    def _extract_object_id(self, obj_name: str) -> Optional[int]:
        """Extract numeric ID from object name (e.g., 'table1' -> 1)."""
        match = re.search(r'(\d+)$', obj_name)
        return int(match.group(1)) if match else None

    def _has_multiple_rooms(self, waypoints: List[Waypoint]) -> bool:
        """Check if task involves multiple rooms."""
        rooms = set(wp.name for wp in waypoints if wp.type == 'room')
        return len(rooms) > 1

    def _deduplicate_waypoints(self, waypoints: List[Waypoint]) -> List[Waypoint]:
        """Remove consecutive duplicate waypoints."""
        if not waypoints:
            return []

        deduplicated = [waypoints[0]]
        for wp in waypoints[1:]:
            prev = deduplicated[-1]
            # Keep if different object or different action
            if wp.name != prev.name or wp.object_id != prev.object_id:
                deduplicated.append(wp)

        return deduplicated

    def get_waypoint_summary(self, task: NavigationTask) -> str:
        """
        Get human-readable summary of waypoints.

        Args:
            task: NavigationTask object

        Returns:
            Summary string
        """
        lines = [f"Task: {task.task_name}"]
        lines.append(f"Waypoints ({len(task.waypoints)}):")

        for i, wp in enumerate(task.waypoints, 1):
            if wp.type == 'room':
                lines.append(f"  {i}. Navigate to {wp.name}")
            elif wp.type == 'object':
                obj_str = f"{wp.name}"
                if wp.object_id:
                    obj_str += f"_{wp.object_id}"
                action_str = wp.action or "visit"
                lines.append(f"  {i}. {action_str.title()} {obj_str}")

        return '\n'.join(lines)


def parse_bddl_nl_task(task_json_path: str) -> NavigationTask:
    """
    Convenience function to parse BDDL NL task from file.

    Args:
        task_json_path: Path to task JSON file

    Returns:
        NavigationTask object
    """
    parser = BDDLNLTaskParser()
    return parser.parse_task_from_file(task_json_path)


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python bddl_nl_task_parser.py <task_json_path>")
        print("\nExample:")
        print("  python bddl_nl_task_parser.py ../task_dataset/01_bringing_water/nl_description.json")
        sys.exit(1)

    task_path = sys.argv[1]

    if not Path(task_path).exists():
        print(f"Error: File not found: {task_path}")
        sys.exit(1)

    # Parse task
    parser = BDDLNLTaskParser()
    task = parser.parse_task_from_file(task_path)

    # Print summary
    print("=" * 80)
    print("BDDL NL TASK PARSING RESULT")
    print("=" * 80)
    print(f"\nTask Name: {task.task_name}")
    print(f"Description: {task.description[:100]}...")
    print(f"\nNumber of Steps: {len(task.steps)}")
    print(f"Number of Waypoints: {len(task.waypoints)}")
    print(f"Multiple Rooms: {task.metadata.get('has_multi_room', False)}")

    print("\n" + "-" * 80)
    print("WAYPOINTS:")
    print("-" * 80)
    for i, wp in enumerate(task.waypoints, 1):
        obj_id_str = str(wp.object_id) if wp.object_id else 'N/A'
        print(f"{i}. Type: {wp.type:10s} | Name: {wp.name:20s} | "
              f"ID: {obj_id_str:5s} | Action: {wp.action or 'N/A'}")

    print("\n" + "-" * 80)
    print("CONSTRAINTS:")
    print("-" * 80)
    for key, value in task.constraints.items():
        print(f"  {key}: {value}")

    print("\n" + "-" * 80)
    print("WAYPOINT SUMMARY:")
    print("-" * 80)
    print(parser.get_waypoint_summary(task))

    print("\n" + "=" * 80)
