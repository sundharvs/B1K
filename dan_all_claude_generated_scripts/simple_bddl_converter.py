#!/usr/bin/env python3
"""
Simple BDDL to Natural Language Converter Example

This is a minimal example showing the core conversion functionality.
"""

import sys
import os

# Add BDDL module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bddl'))

from bddl.activity import Conditions, get_natural_initial_conditions, get_natural_goal_conditions


def simple_convert(activity_name, problem_number=0):
    """
    Simple conversion of BDDL task to natural language.

    Args:
        activity_name (str): Name of the activity (e.g., 'boil_water')
        problem_number (int): Problem instance number (default: 0)

    Returns:
        tuple: (initial_conditions_list, goal_conditions_list)
    """
    # Create Conditions object
    conds = Conditions(
        behavior_activity=activity_name,
        activity_definition=problem_number,
        simulator_name="omnigibson"
    )

    # Get natural language descriptions
    initial_nl = get_natural_initial_conditions(conds)
    goal_nl = get_natural_goal_conditions(conds)

    return initial_nl, goal_nl


# Example usage
if __name__ == '__main__':
    # Example 1: Boil Water
    print("=" * 60)
    print("Example 1: Boil Water Task")
    print("=" * 60)

    initial, goal = simple_convert('boil_water', 0)

    print("\nInitial Conditions:")
    for condition in initial:
        print(f"  - {condition}")

    print("\nGoal Conditions:")
    for condition in goal:
        print(f"  - {condition}")

    # Example 2: Brewing Coffee
    print("\n" + "=" * 60)
    print("Example 2: Brewing Coffee Task")
    print("=" * 60)

    initial, goal = simple_convert('brewing_coffee', 0)

    print("\nInitial Conditions:")
    for condition in initial:
        print(f"  - {condition}")

    print("\nGoal Conditions:")
    for condition in goal:
        print(f"  - {condition}")

    # Example 3: Custom activity from command line
    if len(sys.argv) > 1:
        activity = sys.argv[1]
        problem_num = int(sys.argv[2]) if len(sys.argv) > 2 else 0

        print("\n" + "=" * 60)
        print(f"Example 3: {activity.replace('_', ' ').title()} Task")
        print("=" * 60)

        try:
            initial, goal = simple_convert(activity, problem_num)

            print("\nInitial Conditions:")
            for condition in initial:
                print(f"  - {condition}")

            print("\nGoal Conditions:")
            for condition in goal:
                print(f"  - {condition}")
        except Exception as e:
            print(f"Error: {e}")
