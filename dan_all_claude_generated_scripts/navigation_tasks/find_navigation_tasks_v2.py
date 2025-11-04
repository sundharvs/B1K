#!/usr/bin/env python3
"""
Find navigation-heavy BDDL tasks by looking for multiple rooms.
A simpler approach: tasks with 2+ rooms likely involve navigation.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))

from bddl.activity import Conditions


def analyze_task(activity_name, problem_num=0):
    """Analyze task for rooms and objects."""
    try:
        conds = Conditions(
            behavior_activity=activity_name,
            activity_definition=problem_num,
            simulator_name="omnigibson"
        )

        rooms = set()
        objects_with_rooms = {}

        # Parse initial conditions
        for cond in conds.parsed_initial_conditions:
            if isinstance(cond, list) and len(cond) >= 3:
                if cond[0] == 'inroom':
                    room = cond[2]
                    obj = cond[1]
                    rooms.add(room)
                    objects_with_rooms[obj] = room

        # Count objects
        total_objects = sum(len(obj_list) for obj_list in conds.parsed_objects.values())

        return {
            'activity': activity_name,
            'rooms': list(rooms),
            'room_count': len(rooms),
            'objects': total_objects,
            'success': True
        }

    except Exception as e:
        return {
            'activity': activity_name,
            'success': False,
            'error': str(e)
        }


if __name__ == '__main__':
    activity_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'bddl', 'bddl', 'activity_definitions')
    all_activities = sorted([d for d in os.listdir(activity_dir) if os.path.isdir(os.path.join(activity_dir, d))])

    print(f"Total activities: {len(all_activities)}")
    print("Analyzing all tasks for room count...\n")

    results = []

    for i, activity in enumerate(all_activities, 1):
        if i % 100 == 0:
            print(f"Analyzed {i}/{len(all_activities)}...")

        result = analyze_task(activity, 0)
        if result['success']:
            results.append(result)

    # Filter for navigation-heavy: 2+ rooms
    navigation_tasks = [r for r in results if r['room_count'] >= 2]

    # Sort by room count
    navigation_tasks.sort(key=lambda x: (-x['room_count'], x['activity']))

    print(f"\n\nFound {len(navigation_tasks)} tasks with 2+ rooms (navigation-heavy)!\n")
    print("=" * 90)

    # Show top 60
    for i, task in enumerate(navigation_tasks[:60], 1):
        rooms_str = ', '.join(task['rooms'][:4])
        if len(task['rooms']) > 4:
            rooms_str += f" (+{len(task['rooms'])-4})"
        print(f"{i:3d}. {task['activity']:55s} | R:{task['room_count']} | {rooms_str}")

    # Save full list
    output_file = 'navigation_tasks_full_list.txt'
    with open(output_file, 'w') as f:
        f.write(f"# Navigation-Heavy BDDL Tasks (2+ rooms)\n")
        f.write(f"# Total: {len(navigation_tasks)}\n\n")

        for i, task in enumerate(navigation_tasks, 1):
            f.write(f"{i:3d}. {task['activity']}\n")
            f.write(f"     Rooms ({task['room_count']}): {', '.join(task['rooms'])}\n")
            f.write(f"     Objects: {task['objects']}\n\n")

    print(f"\n\nComplete list saved to: {output_file}")
    print(f"Total: {len(navigation_tasks)} navigation-heavy tasks")

    # Also save just the names for easy processing
    with open('navigation_tasks_names_only.txt', 'w') as f:
        for task in navigation_tasks:
            f.write(f"{task['activity']}\n")

    print("Task names saved to: navigation_tasks_names_only.txt")
