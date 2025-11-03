#!/usr/bin/env python3
"""
Demo script to generate natural language descriptions for all 10 navigation tasks.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from navigation_task_generator_v2 import generate_task, print_task


TASKS = [
    'bringing_water',
    'bringing_in_mail',
    'carrying_in_groceries',
    'bringing_laundry',
    'bringing_newspaper_in',
    'carrying_out_garden_furniture',
    'bringing_in_wood',
    'bringing_glass_to_recycling',
    'bringing_paper_to_recycling',
    'bringing_in_kindling',
]


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("NAVIGATION-HEAVY BDDL TASKS - NATURAL LANGUAGE GENERATION DEMO")
    print("=" * 80 + "\n")

    for i, task in enumerate(TASKS, 1):
        print(f"\n{'#' * 80}")
        print(f"# TASK {i}/10")
        print(f"{'#' * 80}\n")

        try:
            result = generate_task(task, 0)
            print_task(result)
        except Exception as e:
            print(f"Error processing {task}: {e}")
            import traceback
            traceback.print_exc()

        if i < len(TASKS):
            input("\nPress Enter to continue to next task...")
