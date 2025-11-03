#!/usr/bin/env python3
"""
Navigation Task Natural Language Generator V2

Improved version that better handles quantified variables and generates
comprehensive navigation + manipulation descriptions.
"""

import sys
import os

# Add BDDL module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))

from bddl.activity import Conditions


class NavigationTaskGenerator:
    """Generates natural language descriptions for navigation-heavy BDDL tasks."""

    def __init__(self, activity_name, problem_num=0):
        self.activity_name = activity_name
        self.conds = Conditions(
            behavior_activity=activity_name,
            activity_definition=problem_num,
            simulator_name="omnigibson"
        )

        self.initial = self.conds.parsed_initial_conditions
        self.goal = self.conds.parsed_goal_conditions
        self.objects = self.conds.parsed_objects

        # Extracted state
        self.object_rooms = {}          # object -> room
        self.object_containers = {}     # object -> (container, relation)
        self.containers_open = set()    # containers that are initially open
        self.goal_close_containers = set()  # containers that should be closed in goal

    def _clean(self, name):
        """Convert BDDL name to natural language."""
        name = name.lstrip('?')
        base = name.split('.')[0]
        if '_' in name:
            num = name.split('_')[-1]
            if num.isdigit() or num == '*':
                return f"{base}{num}" if num != '*' else base
        return base

    def generate(self):
        """Generate the natural language description."""
        # Parse initial conditions
        self._parse_initial()

        # Parse goal conditions
        goal_info = self._parse_goal()

        # Generate instructions
        steps = self._generate_instructions(goal_info)

        return {
            'task_name': self.activity_name.replace('_', ' ').title(),
            'steps': steps,
            'description': ' '.join(steps)
        }

    def _parse_initial(self):
        """Parse initial conditions to extract object locations."""
        for cond in self.initial:
            if not isinstance(cond, list) or len(cond) < 2:
                continue

            pred = cond[0]

            if pred == 'inroom' and len(cond) >= 3:
                self.object_rooms[cond[1]] = cond[2]

            elif pred == 'inside' and len(cond) >= 3:
                self.object_containers[cond[1]] = (cond[2], 'inside')

            elif pred == 'ontop' and len(cond) >= 3:
                self.object_containers[cond[1]] = (cond[2], 'ontop')

            elif pred == 'open' and len(cond) >= 2:
                self.containers_open.add(cond[1])

    def _parse_goal(self):
        """Parse goal conditions to extract what needs to be done."""
        goal_info = {
            'movements': [],  # List of (objects, target, relation)
            'close_containers': []
        }

        for cond in self.goal:
            self._extract_goal_info(cond, goal_info)

        return goal_info

    def _extract_goal_info(self, cond, goal_info):
        """Recursively extract information from goal conditions."""
        if not isinstance(cond, list) or len(cond) < 2:
            return

        pred = cond[0]

        # Handle quantifiers
        if pred == 'forall' and len(cond) >= 3:
            # forall (?var - type) (condition)
            var_decl = cond[1]
            inner = cond[2]

            # Get the type
            if isinstance(var_decl, list) and len(var_decl) >= 3:
                var_name = var_decl[0]
                var_type = var_decl[2]

                # Find all objects of this type
                matching_objs = self.objects.get(var_type, [])

                # Extract the goal for these objects
                if isinstance(inner, list) and inner[0] in ['ontop', 'inside', 'nextto']:
                    target = inner[2] if len(inner) >= 3 else None
                    relation = inner[0]
                    goal_info['movements'].append((matching_objs, target, relation))
                elif isinstance(inner, list) and inner[0] == 'and':
                    # Multiple conditions - process each
                    for sub_cond in inner[1:]:
                        if isinstance(sub_cond, list) and len(sub_cond) >= 3:
                            if sub_cond[0] in ['ontop', 'inside', 'nextto']:
                                target = sub_cond[2]
                                relation = sub_cond[0]
                                goal_info['movements'].append((matching_objs, target, relation))

        elif pred == 'exists' and len(cond) >= 3:
            inner = cond[2]
            self._extract_goal_info(inner, goal_info)

        elif pred == 'forn' and len(cond) >= 4:
            # forn (n) (?var - type) (condition)
            count = cond[1]
            var_decl = cond[2]
            inner = cond[3]

            if isinstance(var_decl, list) and len(var_decl) >= 3:
                var_type = var_decl[2]
                matching_objs = self.objects.get(var_type, [])

                if isinstance(inner, list) and inner[0] in ['ontop', 'inside', 'nextto']:
                    target = inner[2] if len(inner) >= 3 else None
                    relation = inner[0]
                    goal_info['movements'].append((matching_objs[:count[0]], target, relation))

        elif pred == 'and':
            for sub_cond in cond[1:]:
                self._extract_goal_info(sub_cond, goal_info)

        elif pred == 'or':
            for sub_cond in cond[1:]:
                self._extract_goal_info(sub_cond, goal_info)

        elif pred == 'not' and len(cond) >= 2:
            inner = cond[1]
            if isinstance(inner, list) and inner[0] == 'open' and len(inner) >= 2:
                goal_info['close_containers'].append(inner[1])

        elif pred in ['ontop', 'inside', 'nextto'] and len(cond) >= 3:
            # Direct goal condition (not quantified)
            obj = cond[1]
            target = cond[2]
            # Find all objects of the same type
            obj_type = '.'.join(obj.lstrip('?').split('.')[:-1] if '.' in obj else [obj])
            matching_objs = []
            for obj_list in self.objects.values():
                for o in obj_list:
                    if obj_type in o:
                        matching_objs.append(o)
            if not matching_objs:
                matching_objs = [obj]
            goal_info['movements'].append((matching_objs, target, pred))

        return goal_info

    def _generate_instructions(self, goal_info):
        """Generate step-by-step natural language instructions."""
        steps = []

        if not goal_info['movements']:
            return ["Complete the specified task."]

        for objs, target, relation in goal_info['movements']:
            if not objs or not target:
                continue

            # Get source information
            source_containers = set()
            source_rooms = set()

            for obj in objs:
                if obj in self.object_containers:
                    container, _ = self.object_containers[obj]
                    source_containers.add(container)
                    if container in self.object_rooms:
                        source_rooms.add(self.object_rooms[container])

            # Get destination information
            dest_room = self.object_rooms.get(target, None)

            # Generate steps for this movement
            steps.extend(self._generate_movement_steps(
                objects=objs,
                source_containers=list(source_containers),
                source_rooms=list(source_rooms),
                target=target,
                dest_room=dest_room,
                relation=relation,
                close_containers=goal_info['close_containers']
            ))

        return steps

    def _generate_movement_steps(self, objects, source_containers, source_rooms,
                                  target, dest_room, relation, close_containers):
        """Generate steps for moving objects from source to destination."""
        steps = []

        obj_count = len(objects)
        obj_type = self._get_type_name(objects[0]) if objects else "object"

        # Navigate to source room
        if source_rooms:
            source_room = self._clean(source_rooms[0])
            steps.append(f"Go to the {source_room}.")

        # Handle source container
        if source_containers:
            source_container = source_containers[0]
            container_name = self._clean(source_container)

            # Approach container
            steps.append(f"Approach the {container_name}.")

            # Open if needed
            if source_container not in self.containers_open:
                steps.append(f"Open the {container_name}.")

            # Grasp objects
            if obj_count == 1:
                steps.append(f"Grasp the {obj_type} from the {container_name}.")
            else:
                steps.append(f"Grasp {obj_count} {obj_type}s from the {container_name}.")

            # Close if required
            if source_container in close_containers:
                steps.append(f"Close the {container_name}.")
        else:
            # Objects are just on a surface
            if obj_count == 1:
                steps.append(f"Grasp the {obj_type}.")
            else:
                steps.append(f"Grasp the {obj_count} {obj_type}s.")

        # Navigate to destination room
        if dest_room and dest_room not in source_rooms:
            dest_room_name = self._clean(dest_room)
            steps.append(f"Navigate to the {dest_room_name}.")

        # Handle destination
        target_name = self._clean(target)

        # Approach target
        steps.append(f"Approach the {target_name}.")

        # Open if placing inside
        if relation == 'inside':
            steps.append(f"Open the {target_name}.")

        # Place objects
        rel_text = {
            'ontop': 'on top of',
            'inside': 'inside',
            'nextto': 'next to'
        }.get(relation, 'near')

        if obj_count == 1:
            steps.append(f"Place the {obj_type} {rel_text} the {target_name}.")
        else:
            steps.append(f"Place the {obj_count} {obj_type}s {rel_text} the {target_name}.")

        # Close if required
        if target in close_containers:
            steps.append(f"Close the {target_name}.")

        return steps

    def _get_type_name(self, obj_name):
        """Extract clean type name from BDDL object name."""
        obj_name = obj_name.lstrip('?')
        parts = obj_name.split('.')
        return parts[0].replace('_', ' ')


def generate_task(activity_name, problem_num=0):
    """Generate navigation task description."""
    gen = NavigationTaskGenerator(activity_name, problem_num)
    return gen.generate()


def print_task(result):
    """Pretty print the task."""
    print("=" * 80)
    print(f"TASK: {result['task_name']}")
    print("=" * 80)
    print("\nSTEP-BY-STEP INSTRUCTIONS:")
    print("-" * 80)
    for i, step in enumerate(result['steps'], 1):
        print(f"{i}. {step}")
    print("\n" + "-" * 80)
    print("FULL DESCRIPTION:")
    print("-" * 80)
    print(result['description'])
    print("\n" + "=" * 80)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        activity = sys.argv[1]
        problem_num = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        result = generate_task(activity, problem_num)
        print_task(result)
    else:
        print("Usage: python navigation_task_generator_v2.py <activity_name> [problem_number]")
