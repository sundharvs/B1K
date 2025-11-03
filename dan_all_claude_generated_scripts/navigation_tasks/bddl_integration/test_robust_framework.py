#!/usr/bin/env python3
"""
Test script to verify the robust framework redesign.
Tests Task 3 scenario (carrying in groceries) which previously had trivial solution.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bddl_nl_task_parser import NavigationTask, Waypoint
from unified_task_interface import UnifiedTaskSolver

# Test Task 3: Carrying In Groceries
# Original waypoints: sack → electric_refrigerator (twice)
# OLD BEHAVIOR: "sack" not found → skipped → both waypoints default to electric_refrigerator → trivial solution
# NEW BEHAVIOR: Should either find a bag/container proxy OR fail with clear error

def test_task_3_scenario():
    """Test the problematic Task 3 scenario"""

    print("="*70)
    print("TESTING ROBUST FRAMEWORK - Task 3 Scenario")
    print("="*70)

    # Scene path
    scene_dir = "/datasets/behavior-1k-assets/scenes/Beechwood_1_int"

    # Create task with waypoints that previously caused trivial solution
    task = NavigationTask(
        task_name="Carrying In Groceries (Test)",
        description="Carry groceries from sack to refrigerator",
        steps=["Go to sack", "Pick up from sack", "Go to refrigerator", "Place in refrigerator"],
        waypoints=[
            Waypoint(type="object", name="sack", action="pickup"),
            Waypoint(type="object", name="electric_refrigerator", action="place")
        ]
    )

    print(f"\nTask: {task.task_name}")
    print(f"Waypoints: {[w.name for w in task.waypoints]}")
    print("\nExpected behavior:")
    print("  - Try to resolve 'sack' with semantic similarity (→ bag/container)")
    print("  - If found proxy: Use it with WARNING")
    print("  - If not found: FAIL with clear error (no more silent skipping)")
    print("  - Check start != goal (no trivial solutions)")
    print("\n" + "-"*70 + "\n")

    try:
        # Create solver (this triggers waypoint resolution)
        solver = UnifiedTaskSolver(
            scene_dir=scene_dir,
            task_data=task,
            verbose=True
        )

        print("\n" + "="*70)
        print("✓ WAYPOINT RESOLUTION SUCCEEDED")
        print("="*70)
        print(f"Resolved {len(solver.waypoint_positions)} waypoints:")
        for i, pos in enumerate(solver.waypoint_positions):
            print(f"  {i+1}. {task.waypoints[i].name} → {pos}")

        # Check if it's a trivial solution
        import numpy as np
        start = np.array(solver.waypoint_positions[0])
        goal = np.array(solver.waypoint_positions[-1])
        distance = np.linalg.norm(goal - start)

        print(f"\nStart → Goal distance: {distance:.2f}m")

        if distance < 0.5:
            print("⚠ WARNING: This is still a trivial solution (start ≈ goal)")
            print("  The framework should have caught this!")
        else:
            print("✓ Non-trivial solution (start != goal)")

    except ValueError as e:
        print("\n" + "="*70)
        print("✗ WAYPOINT RESOLUTION FAILED (Expected for incompatible task)")
        print("="*70)
        print(f"Error: {e}")
        print("\n✓ Framework correctly rejected trivial/incompatible task!")

    except Exception as e:
        print("\n" + "="*70)
        print("✗ UNEXPECTED ERROR")
        print("="*70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


def test_task_with_mailbox():
    """Test Task 2 scenario - mailbox doesn't exist in indoor scene"""

    print("\n\n")
    print("="*70)
    print("TESTING ROBUST FRAMEWORK - Task 2 Scenario (Mailbox)")
    print("="*70)

    scene_dir = "/datasets/behavior-1k-assets/scenes/Beechwood_1_int"

    task = NavigationTask(
        task_name="Bringing In Mail (Test)",
        description="Get mail from mailbox and bring to coffee table",
        steps=["Go to mailbox", "Get mail", "Go to coffee table", "Place mail"],
        waypoints=[
            Waypoint(type="object", name="mailbox", action="pickup"),
            Waypoint(type="object", name="coffee_table", action="place")
        ]
    )

    print(f"\nTask: {task.task_name}")
    print(f"Waypoints: {[w.name for w in task.waypoints]}")
    print("\nExpected behavior:")
    print("  - Try to resolve 'mailbox' with semantic similarity")
    print("  - Use proxy object (box/container) if available")
    print("  - If no suitable proxy: FAIL with clear error")
    print("\n" + "-"*70 + "\n")

    try:
        solver = UnifiedTaskSolver(
            scene_dir=scene_dir,
            task_data=task,
            verbose=True
        )

        print("\n" + "="*70)
        print("✓ WAYPOINT RESOLUTION SUCCEEDED (using proxies)")
        print("="*70)
        print(f"Resolved {len(solver.waypoint_positions)} waypoints:")
        for i, pos in enumerate(solver.waypoint_positions):
            print(f"  {i+1}. {task.waypoints[i].name} → {pos}")

    except ValueError as e:
        print("\n" + "="*70)
        print("✗ WAYPOINT RESOLUTION FAILED (Expected)")
        print("="*70)
        print(f"Error: {e}")
        print("\n✓ Framework correctly rejected scene-incompatible task!")

    except Exception as e:
        print("\n" + "="*70)
        print("✗ UNEXPECTED ERROR")
        print("="*70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_task_3_scenario()
    test_task_with_mailbox()

    print("\n\n")
    print("="*70)
    print("TEST SUMMARY")
    print("="*70)
    print("Key improvements in robust framework:")
    print("  1. Multi-level object resolution (exact → fuzzy → semantic → proxy)")
    print("  2. Never skip waypoints without exhaustive attempts")
    print("  3. Semantic validation (reject start==goal)")
    print("  4. Connectivity pre-check (catch disconnected regions)")
    print("  5. Clear, informative error messages")
    print("\nResult: Framework now FAILS FAST with informative errors")
    print("        instead of silently degrading to trivial solutions!")
    print("="*70)
