#!/usr/bin/env python3
"""
Test script for all 10 curated navigation-heavy BDDL tasks.

This script generates natural language descriptions for all navigation tasks
and displays them in a readable format.
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from navigation_task_generator import generate_navigation_task_description, print_task_description


# List of 10 curated navigation-heavy tasks
NAVIGATION_TASKS = [
    ('bringing_water', 0),
    ('bringing_in_mail', 0),
    ('carrying_in_groceries', 0),
    ('bringing_laundry', 0),
    ('bringing_newspaper_in', 0),
    ('carrying_out_garden_furniture', 0),
    ('bringing_in_wood', 0),
    ('bringing_glass_to_recycling', 0),
    ('bringing_paper_to_recycling', 0),
    ('bringing_in_kindling', 0),
]


def test_single_task(activity_name, problem_num=0, verbose=True):
    """
    Test a single navigation task.

    Args:
        activity_name (str): BDDL activity name
        problem_num (int): Problem instance number
        verbose (bool): Print detailed output

    Returns:
        dict: Task description
    """
    try:
        description = generate_navigation_task_description(activity_name, problem_num)

        if verbose:
            print_task_description(description)

        return description
    except Exception as e:
        print(f"Error processing {activity_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_all_tasks(verbose=True):
    """
    Test all 10 curated navigation tasks.

    Args:
        verbose (bool): Print detailed output for each task

    Returns:
        list: List of task descriptions
    """
    results = []

    print("\n" + "=" * 80)
    print("TESTING ALL 10 NAVIGATION-HEAVY BDDL TASKS")
    print("=" * 80 + "\n")

    for i, (activity, problem_num) in enumerate(NAVIGATION_TASKS, 1):
        print(f"\n{'#' * 80}")
        print(f"# Task {i}/10: {activity}")
        print(f"{'#' * 80}\n")

        description = test_single_task(activity, problem_num, verbose)
        if description:
            results.append(description)

        if i < len(NAVIGATION_TASKS):
            print("\n" + "~" * 80 + "\n")

    return results


def generate_summary(results):
    """Generate a summary of all tested tasks."""
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\nTotal tasks tested: {len(results)}")
    print(f"Successful: {len([r for r in results if r is not None])}")

    print("\n" + "-" * 80)
    print("Tasks by average step count:")
    print("-" * 80)

    tasks_with_steps = [(r['task_name'], len(r['step_by_step_instructions'])) for r in results if r]
    tasks_with_steps.sort(key=lambda x: x[1], reverse=True)

    for task_name, step_count in tasks_with_steps:
        print(f"  {task_name:40s} : {step_count} steps")

    print("\n" + "=" * 80)


def export_to_text_file(results, output_file='navigation_task_descriptions.txt'):
    """Export all task descriptions to a text file."""
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("NAVIGATION-HEAVY BDDL TASKS - NATURAL LANGUAGE DESCRIPTIONS\n")
        f.write("=" * 80 + "\n\n")

        for i, description in enumerate(results, 1):
            if description:
                f.write(f"\n{'#' * 80}\n")
                f.write(f"# Task {i}: {description['task_name']}\n")
                f.write(f"{'#' * 80}\n\n")

                f.write("-" * 80 + "\n")
                f.write("STEP-BY-STEP INSTRUCTIONS:\n")
                f.write("-" * 80 + "\n")
                for j, step in enumerate(description['step_by_step_instructions'], 1):
                    f.write(f"{j}. {step}\n")

                f.write("\n" + "-" * 80 + "\n")
                f.write("FULL DESCRIPTION:\n")
                f.write("-" * 80 + "\n")
                f.write(description['full_description'] + "\n\n")

    print(f"\nTask descriptions exported to: {output_file}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Test navigation-heavy BDDL tasks'
    )
    parser.add_argument('--task', '-t', type=str,
                        help='Test a specific task by name (e.g., bringing_water)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Minimal output')
    parser.add_argument('--export', '-e', type=str,
                        help='Export results to text file')

    args = parser.parse_args()

    if args.task:
        # Test specific task
        test_single_task(args.task, 0, verbose=not args.quiet)
    else:
        # Test all tasks
        results = test_all_tasks(verbose=not args.quiet)

        if not args.quiet:
            generate_summary(results)

        if args.export:
            export_to_text_file(results, args.export)
