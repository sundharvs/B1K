#!/usr/bin/env python3
"""
BDDL to Natural Language Converter

This script demonstrates how to convert BDDL (Behavior Domain Definition Language)
task specifications into natural language descriptions.

Usage:
    python bddl_to_natural_language.py <path_to_bddl_file>

Example:
    python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/boil_water/problem0.bddl
    python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl
"""

import sys
import os
import argparse

# Add BDDL module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bddl'))

from bddl.activity import Conditions, get_natural_initial_conditions, get_natural_goal_conditions
from bddl.parsing import parse_problem, gen_natural_language_conditions


def convert_bddl_file_to_natural_language(bddl_file_path):
    """
    Convert a BDDL file to natural language descriptions.

    Args:
        bddl_file_path (str): Path to the BDDL file

    Returns:
        dict: Dictionary containing parsed information and natural language descriptions
    """
    # Extract activity name and problem number from file path
    # Expected format: .../activity_name/problemN.bddl
    path_parts = bddl_file_path.split(os.sep)
    activity_name = None
    problem_num = 0

    for i, part in enumerate(path_parts):
        if part.startswith('problem') and part.endswith('.bddl'):
            problem_str = part.replace('problem', '').replace('.bddl', '')
            try:
                problem_num = int(problem_str)
            except ValueError:
                problem_num = 0
            if i > 0:
                activity_name = path_parts[i-1]
            break

    if activity_name is None:
        # If we can't parse from path, try reading the file directly
        print(f"Warning: Could not parse activity name from path. Using predefined_problem mode.")
        with open(bddl_file_path, 'r') as f:
            bddl_content = f.read()

        # Create Conditions object with predefined problem
        conds = Conditions(
            behavior_activity=None,
            activity_definition=0,
            simulator_name="omnigibson",
            predefined_problem=bddl_content
        )
    else:
        # Create Conditions object using activity name and problem number
        conds = Conditions(
            behavior_activity=activity_name,
            activity_definition=problem_num,
            simulator_name="omnigibson"
        )

    # Generate natural language descriptions
    initial_conditions_nl = get_natural_initial_conditions(conds)
    goal_conditions_nl = get_natural_goal_conditions(conds)

    return {
        'activity_name': activity_name if activity_name else "Unknown",
        'problem_number': problem_num,
        'bddl_file': bddl_file_path,
        'objects': conds.parsed_objects,
        'parsed_initial_conditions': conds.parsed_initial_conditions,
        'parsed_goal_conditions': conds.parsed_goal_conditions,
        'initial_conditions_natural_language': initial_conditions_nl,
        'goal_conditions_natural_language': goal_conditions_nl
    }


def display_results(results):
    """
    Display the conversion results in a readable format.

    Args:
        results (dict): Results from convert_bddl_file_to_natural_language
    """
    print("=" * 80)
    print(f"BDDL to Natural Language Conversion")
    print("=" * 80)
    print(f"\nActivity: {results['activity_name']}")
    print(f"Problem Number: {results['problem_number']}")
    print(f"BDDL File: {results['bddl_file']}")

    print("\n" + "-" * 80)
    print("OBJECTS IN THE SCENE:")
    print("-" * 80)
    for obj_name, obj_type in results['objects'].items():
        print(f"  - {obj_name}: {obj_type}")

    print("\n" + "-" * 80)
    print("INITIAL CONDITIONS (Natural Language):")
    print("-" * 80)
    if results['initial_conditions_natural_language']:
        for i, condition in enumerate(results['initial_conditions_natural_language'], 1):
            print(f"{i}. {condition}")
    else:
        print("  (No initial conditions)")

    print("\n" + "-" * 80)
    print("GOAL CONDITIONS (Natural Language):")
    print("-" * 80)
    if results['goal_conditions_natural_language']:
        for i, condition in enumerate(results['goal_conditions_natural_language'], 1):
            print(f"{i}. {condition}")
    else:
        print("  (No goal conditions)")

    print("\n" + "=" * 80)
    print("TASK SUMMARY:")
    print("=" * 80)
    print(f"Task: {results['activity_name'].replace('_', ' ').title()}")
    print("\nGoal:")
    if results['goal_conditions_natural_language']:
        for condition in results['goal_conditions_natural_language']:
            print(f"  • {condition}")
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Convert BDDL task specifications to natural language',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s ../bddl/bddl/activity_definitions/boil_water/problem0.bddl
  %(prog)s ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl
        """
    )
    parser.add_argument('bddl_file', help='Path to the BDDL file to convert')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Only print goal conditions (minimal output)')

    args = parser.parse_args()

    # Check if file exists
    if not os.path.exists(args.bddl_file):
        print(f"Error: File not found: {args.bddl_file}", file=sys.stderr)
        sys.exit(1)

    try:
        # Convert BDDL to natural language
        results = convert_bddl_file_to_natural_language(args.bddl_file)

        # Display results
        if args.quiet:
            print(f"Task: {results['activity_name'].replace('_', ' ').title()}")
            print("Goal:")
            for condition in results['goal_conditions_natural_language']:
                print(f"  • {condition}")
        else:
            display_results(results)

    except Exception as e:
        print(f"Error converting BDDL file: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
