#!/usr/bin/env python3
"""
Navigation Task Natural Language Generator

This framework generates detailed natural language task descriptions that include
both navigation requirements and manipulation actions from BDDL specifications.

Example:
    BDDL Goal: Two bottles on top of the coffee table
    Generated NL: "Go to the kitchen, then to the fridge. Open the fridge door and
                   grasp two bottles in it. Then close the fridge door. Next travel
                   to the living room coffee table area. Finally place the two bottles
                   on top of the table."
"""

import sys
import os

# Add BDDL module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))

from bddl.activity import Conditions
from collections import defaultdict


class NavigationTaskAnalyzer:
    """Analyzes BDDL tasks to extract navigation and manipulation requirements."""

    def __init__(self, activity_name, problem_num=0):
        """
        Initialize analyzer with a BDDL task.

        Args:
            activity_name (str): Name of the activity
            problem_num (int): Problem instance number
        """
        self.activity_name = activity_name
        self.problem_num = problem_num

        # Load BDDL conditions
        self.conds = Conditions(
            behavior_activity=activity_name,
            activity_definition=problem_num,
            simulator_name="omnigibson"
        )

        # Parse initial and goal conditions
        self.initial_conditions = self.conds.parsed_initial_conditions
        self.goal_conditions = self.conds.parsed_goal_conditions
        self.objects = self.conds.parsed_objects

        # Extracted information
        self.object_locations = {}  # object -> (room, container/surface)
        self.object_rooms = {}      # object -> room
        self.containers_state = {}  # container -> 'open' or 'closed'
        self.goal_locations = {}    # object -> target location
        self.goal_predicates = []   # list of goal predicates

    def _clean_name(self, obj_name):
        """Convert BDDL object name to clean natural language name."""
        # Remove '?' prefix
        obj_name = obj_name.lstrip('?')
        # Get base name and instance number
        parts = obj_name.split('.')
        base = parts[0]
        # Extract instance number if present
        if '_' in obj_name:
            instance = obj_name.split('_')[-1]
            return f"{base}{instance}"
        return base

    def analyze(self):
        """Analyze the BDDL task to extract navigation and manipulation info."""
        # Parse initial conditions
        for condition in self.initial_conditions:
            self._parse_initial_condition(condition)

        # Parse goal conditions
        for condition in self.goal_conditions:
            self._parse_goal_condition(condition)

        return self._generate_task_description()

    def _parse_initial_condition(self, condition):
        """Parse a single initial condition."""
        if not isinstance(condition, list) or len(condition) == 0:
            return

        predicate = condition[0]

        if predicate == 'inroom' and len(condition) >= 3:
            obj = condition[1]
            room = condition[2]
            self.object_rooms[obj] = room

        elif predicate == 'ontop' and len(condition) >= 3:
            obj = condition[1]
            surface = condition[2]
            if surface in self.object_rooms:
                room = self.object_rooms[surface]
                self.object_locations[obj] = (room, surface, 'ontop')

        elif predicate == 'inside' and len(condition) >= 3:
            obj = condition[1]
            container = condition[2]
            if container in self.object_rooms:
                room = self.object_rooms[container]
                self.object_locations[obj] = (room, container, 'inside')

        elif predicate == 'open' and len(condition) >= 2:
            container = condition[1]
            self.containers_state[container] = 'open'

    def _parse_goal_condition(self, condition):
        """Parse a single goal condition to extract target locations."""
        if not isinstance(condition, list) or len(condition) == 0:
            return

        predicate = condition[0]

        # Handle forall, exists, forn quantifiers
        if predicate in ['forall', 'exists', 'forn', 'fornpairs', 'forpairs']:
            # Recursively parse the inner condition
            if predicate == 'forn' and len(condition) >= 4:
                inner_condition = condition[3]
                self._parse_goal_condition(inner_condition)
            elif len(condition) >= 3:
                inner_condition = condition[2] if predicate == 'forall' or predicate == 'exists' else condition[2]
                if isinstance(inner_condition, list):
                    self._parse_goal_condition(inner_condition)
            return

        # Handle logical operators
        if predicate in ['and', 'or']:
            for sub_condition in condition[1:]:
                self._parse_goal_condition(sub_condition)
            return

        if predicate == 'not' and len(condition) >= 2:
            # Store as a negative goal
            inner = condition[1]
            if isinstance(inner, list) and len(inner) >= 2:
                self.goal_predicates.append(('not', inner[0], inner[1:]))
            return

        # Store the goal predicate
        if len(condition) >= 2:
            self.goal_predicates.append((predicate, condition[1:]))

    def _generate_task_description(self):
        """Generate natural language task description with navigation steps."""
        # Analyze what needs to be moved where
        objects_to_move = self._identify_objects_to_move()

        if not objects_to_move:
            return self._generate_simple_description()

        # Group objects by source and destination
        movements = self._organize_movements(objects_to_move)

        # Generate step-by-step instructions
        steps = []
        for movement in movements:
            steps.extend(self._generate_movement_steps(movement))

        return {
            'task_name': self.activity_name.replace('_', ' ').title(),
            'objects_to_move': objects_to_move,
            'movements': movements,
            'step_by_step_instructions': steps,
            'full_description': ' '.join(steps)
        }

    def _identify_objects_to_move(self):
        """Identify which objects need to be moved based on initial and goal conditions."""
        objects_to_move = []

        for predicate_info in self.goal_predicates:
            if len(predicate_info) == 2:
                predicate, args = predicate_info
            else:
                continue

            if predicate in ['ontop', 'inside', 'nextto']:
                if len(args) >= 2:
                    obj = args[0]
                    target = args[1]

                    # Get current location
                    current_loc = self.object_locations.get(obj, (None, None, None))
                    current_container = current_loc[1] if len(current_loc) > 1 else None
                    current_room = current_loc[0] if len(current_loc) > 0 else None

                    # Get target room
                    target_room = self.object_rooms.get(target, None)

                    objects_to_move.append({
                        'object': obj,
                        'current_location': current_loc,
                        'current_room': current_room,
                        'current_container': current_container,
                        'target': target,
                        'target_room': target_room,
                        'relationship': predicate
                    })

        return objects_to_move

    def _organize_movements(self, objects_to_move):
        """Organize objects by their source and destination for efficient description."""
        # Group by source container and destination
        movements = defaultdict(lambda: {
            'objects': [],
            'source_room': None,
            'source_container': None,
            'dest_room': None,
            'dest_container': None,
            'relationship': None
        })

        for obj_info in objects_to_move:
            key = (obj_info['current_container'], obj_info['target'])
            movements[key]['objects'].append(obj_info['object'])
            movements[key]['source_room'] = obj_info['current_room']
            movements[key]['source_container'] = obj_info['current_container']
            movements[key]['dest_room'] = obj_info['target_room']
            movements[key]['dest_container'] = obj_info['target']
            movements[key]['relationship'] = obj_info['relationship']

        return list(movements.values())

    def _generate_movement_steps(self, movement):
        """Generate natural language steps for a single movement group."""
        steps = []

        source_room = self._clean_name(movement['source_room']) if movement['source_room'] else "the area"
        source_container = self._clean_name(movement['source_container']) if movement['source_container'] else None
        dest_room = self._clean_name(movement['dest_room']) if movement['dest_room'] else "the area"
        dest_container = self._clean_name(movement['dest_container']) if movement['dest_container'] else None

        objects = movement['objects']
        obj_count = len(objects)
        obj_name = self._clean_name(objects[0]) if obj_count == 1 else self._get_object_type(objects[0])

        # Step 1: Navigate to source room
        if source_room and source_room != "the area":
            steps.append(f"Go to the {source_room}.")

        # Step 2: Navigate to source container
        if source_container:
            steps.append(f"Approach the {source_container}.")

        # Step 3: Open source container if it exists
        if source_container and self.containers_state.get(movement['source_container'], 'closed') != 'open':
            steps.append(f"Open the {source_container}.")

        # Step 4: Grasp object(s)
        if obj_count == 1:
            obj_clean = self._clean_name(objects[0])
            if source_container:
                steps.append(f"Grasp the {obj_clean} from the {source_container}.")
            else:
                steps.append(f"Grasp the {obj_clean}.")
        else:
            if source_container:
                steps.append(f"Grasp {obj_count} {obj_name}s from the {source_container}.")
            else:
                steps.append(f"Grasp {obj_count} {obj_name}s.")

        # Step 5: Close source container if required in goal
        source_should_close = any(
            p[0] == 'not' and p[1] == 'open' and len(p[2]) > 0 and p[2][0] == movement['source_container']
            for p in self.goal_predicates if len(p) == 3
        )
        if source_container and source_should_close:
            steps.append(f"Close the {source_container}.")

        # Step 6: Navigate to destination room
        if dest_room and dest_room != source_room and dest_room != "the area":
            steps.append(f"Navigate to the {dest_room}.")

        # Step 7: Approach destination container/surface
        if dest_container:
            steps.append(f"Approach the {dest_container}.")

        # Step 8: Open destination container if needed
        dest_should_open = movement['relationship'] == 'inside' and dest_container
        if dest_should_open:
            steps.append(f"Open the {dest_container}.")

        # Step 9: Place object(s)
        relationship = movement['relationship']
        if relationship == 'ontop':
            rel_text = "on top of"
        elif relationship == 'inside':
            rel_text = "inside"
        elif relationship == 'nextto':
            rel_text = "next to"
        else:
            rel_text = "near"

        if obj_count == 1:
            obj_clean = self._clean_name(objects[0])
            steps.append(f"Place the {obj_clean} {rel_text} the {dest_container}.")
        else:
            steps.append(f"Place the {obj_count} {obj_name}s {rel_text} the {dest_container}.")

        # Step 10: Close destination container if required
        dest_should_close = any(
            p[0] == 'not' and p[1] == 'open' and len(p[2]) > 0 and p[2][0] == movement['dest_container']
            for p in self.goal_predicates if len(p) == 3
        )
        if dest_container and dest_should_close:
            steps.append(f"Close the {dest_container}.")

        return steps

    def _get_object_type(self, obj_name):
        """Extract the object type from the BDDL object name."""
        obj_name = obj_name.lstrip('?')
        parts = obj_name.split('.')
        return parts[0].replace('_', ' ')

    def _generate_simple_description(self):
        """Generate a simple description if navigation analysis fails."""
        return {
            'task_name': self.activity_name.replace('_', ' ').title(),
            'objects_to_move': [],
            'movements': [],
            'step_by_step_instructions': ["Complete the task as specified in the BDDL goal conditions."],
            'full_description': "Complete the task as specified in the BDDL goal conditions."
        }


def generate_navigation_task_description(activity_name, problem_num=0):
    """
    Generate natural language task description with navigation and manipulation steps.

    Args:
        activity_name (str): BDDL activity name
        problem_num (int): Problem instance number

    Returns:
        dict: Task description with step-by-step instructions
    """
    analyzer = NavigationTaskAnalyzer(activity_name, problem_num)
    return analyzer.analyze()


def print_task_description(description):
    """Pretty print the task description."""
    print("=" * 80)
    print(f"TASK: {description['task_name']}")
    print("=" * 80)

    if description['objects_to_move']:
        print("\nOBJECTS TO MOVE:")
        for obj_info in description['objects_to_move']:
            print(f"  - {obj_info}")

    print("\n" + "-" * 80)
    print("STEP-BY-STEP INSTRUCTIONS:")
    print("-" * 80)
    for i, step in enumerate(description['step_by_step_instructions'], 1):
        print(f"{i}. {step}")

    print("\n" + "-" * 80)
    print("FULL DESCRIPTION:")
    print("-" * 80)
    print(description['full_description'])
    print("\n" + "=" * 80)


if __name__ == '__main__':
    # Example usage
    if len(sys.argv) > 1:
        activity = sys.argv[1]
        problem_num = int(sys.argv[2]) if len(sys.argv) > 2 else 0

        description = generate_navigation_task_description(activity, problem_num)
        print_task_description(description)
    else:
        print("Usage: python navigation_task_generator.py <activity_name> [problem_number]")
        print("\nExample:")
        print("  python navigation_task_generator.py bringing_water 0")
