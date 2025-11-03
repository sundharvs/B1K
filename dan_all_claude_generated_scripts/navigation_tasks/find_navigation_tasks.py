#!/usr/bin/env python3
"""
Find navigation-heavy BDDL tasks by analyzing their room transitions.
"""

import sys
import os
import re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))

from bddl.activity import Conditions


def analyze_task_for_navigation(activity_name, problem_num=0):
    """
    Analyze if a task involves navigation between rooms.

    Returns:
        dict: Analysis results including room count, object movements, etc.
    """
    try:
        conds = Conditions(
            behavior_activity=activity_name,
            activity_definition=problem_num,
            simulator_name="omnigibson"
        )

        # Track rooms mentioned
        rooms = set()
        object_rooms = {}

        # Parse initial conditions
        for cond in conds.parsed_initial_conditions:
            if isinstance(cond, list) and len(cond) >= 3:
                if cond[0] == 'inroom':
                    obj = cond[1]
                    room = cond[2]
                    rooms.add(room)
                    object_rooms[obj] = room

        # Parse goal conditions to see if objects move between rooms
        goal_involves_movement = False
        goal_rooms = set()

        def check_goal(cond):
            nonlocal goal_involves_movement, goal_rooms
            if not isinstance(cond, list) or len(cond) < 2:
                return

            pred = cond[0]

            # Check for quantifiers
            if pred in ['forall', 'exists', 'forn']:
                if pred == 'forn' and len(cond) >= 4:
                    check_goal(cond[3])
                elif len(cond) >= 3:
                    check_goal(cond[2])
            elif pred in ['and', 'or']:
                for sub in cond[1:]:
                    check_goal(sub)
            elif pred in ['ontop', 'inside', 'nextto']:
                if len(cond) >= 3:
                    target = cond[2]
                    if target in object_rooms:
                        goal_rooms.add(object_rooms[target])
                        goal_involves_movement = True

        for goal_cond in conds.parsed_goal_conditions:
            check_goal(goal_cond)

        # A task is navigation-heavy if it has multiple rooms and movement
        is_navigation_heavy = len(rooms) >= 2 and (len(goal_rooms) >= 1 or goal_involves_movement)

        return {
            'activity': activity_name,
            'is_navigation_heavy': is_navigation_heavy,
            'total_rooms': len(rooms),
            'rooms': list(rooms),
            'goal_rooms': list(goal_rooms),
            'room_transition': len(rooms) >= 2 and len(goal_rooms) >= 1
        }

    except Exception as e:
        return {
            'activity': activity_name,
            'is_navigation_heavy': False,
            'error': str(e)
        }


if __name__ == '__main__':
    # Get all activities
    activity_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'bddl', 'bddl', 'activity_definitions')

    all_activities = [d for d in os.listdir(activity_dir) if os.path.isdir(os.path.join(activity_dir, d))]

    # Filter by keywords first
    keywords = ['bringing', 'carrying', 'putting', 'taking', 'getting', 'delivering',
                'packing', 'picking', 'placing', 'storing', 'moving', 'fetch', 'transport']

    candidate_activities = [a for a in all_activities if any(kw in a for kw in keywords)]

    print(f"Found {len(candidate_activities)} candidate activities with navigation keywords")
    print("Analyzing for actual room transitions...\n")

    navigation_tasks = []

    for i, activity in enumerate(candidate_activities, 1):
        if i % 10 == 0:
            print(f"Analyzed {i}/{len(candidate_activities)}...")

        result = analyze_task_for_navigation(activity, 0)

        if result['is_navigation_heavy']:
            navigation_tasks.append(result)

    print(f"\n\nFound {len(navigation_tasks)} navigation-heavy tasks!\n")
    print("=" * 80)

    # Sort by room count
    navigation_tasks.sort(key=lambda x: x['total_rooms'], reverse=True)

    for i, task in enumerate(navigation_tasks[:50], 1):  # Show top 50
        rooms_str = ', '.join(task['rooms'][:3])
        if len(task['rooms']) > 3:
            rooms_str += f" (+{len(task['rooms'])-3} more)"
        print(f"{i:3d}. {task['activity']:50s} | Rooms: {task['total_rooms']} ({rooms_str})")

    # Save to file
    output_file = 'navigation_heavy_tasks_list.txt'
    with open(output_file, 'w') as f:
        f.write("# Navigation-Heavy BDDL Tasks\n")
        f.write(f"# Total found: {len(navigation_tasks)}\n\n")

        for i, task in enumerate(navigation_tasks, 1):
            f.write(f"{i}. {task['activity']}\n")
            f.write(f"   Rooms ({task['total_rooms']}): {', '.join(task['rooms'])}\n")
            if task.get('goal_rooms'):
                f.write(f"   Goal rooms: {', '.join(task['goal_rooms'])}\n")
            f.write("\n")

    print(f"\n\nFull list saved to: {output_file}")
    print(f"Total navigation-heavy tasks: {len(navigation_tasks)}")
