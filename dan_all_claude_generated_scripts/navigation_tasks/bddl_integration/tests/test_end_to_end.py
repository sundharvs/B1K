#!/usr/bin/env python3
"""
End-to-End Integration Tests

Tests the full pipeline from BDDL NL task to planned path.
"""

import sys
from pathlib import Path
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from unified_task_interface import UnifiedTaskSolver, solve_bddl_task


def test_parse_and_resolve():
    """Test 1: Parse BDDL NL task and resolve locations"""
    print("=" * 70)
    print("TEST 1: Parse BDDL NL Task and Resolve Locations")
    print("=" * 70)

    scene_dir = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    task_json = "../task_dataset/01_bringing_water/nl_description.json"

    # Check if files exist
    if not Path(scene_dir).exists():
        print(f"✗ Scene directory not found: {scene_dir}")
        return False

    if not Path(task_json).exists():
        print(f"✗ Task JSON not found: {task_json}")
        return False

    try:
        solver = UnifiedTaskSolver(scene_dir, task_json, verbose=True)

        summary = solver.get_summary()

        print("\n✓ SUCCESS: Task parsed and locations resolved")
        print(f"  Task: {summary['task_name']}")
        print(f"  Waypoints: {summary['num_waypoints']}")
        print(f"  Resolved: {summary['resolved_positions']}")

        return True

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_environment_creation():
    """Test 2: Create multi-waypoint environment"""
    print("\n" + "=" * 70)
    print("TEST 2: Create Multi-Waypoint Environment")
    print("=" * 70)

    scene_dir = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    task_json = "../task_dataset/01_bringing_water/nl_description.json"

    try:
        solver = UnifiedTaskSolver(scene_dir, task_json, verbose=False)
        env = solver.create_environment()

        print(f"\n✓ SUCCESS: Environment created")
        print(f"  Start: {env.start_pos}")
        print(f"  Waypoints: {len(env.waypoints)}")
        print(f"  Goal: {env.goal_pos}")
        print(f"  Obstacles: {len(env.obstacles)}")

        return True

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_astar_planning():
    """Test 3: Solve with A* planner"""
    print("\n" + "=" * 70)
    print("TEST 3: Solve with A* Planner")
    print("=" * 70)

    scene_dir = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    task_json = "../task_dataset/01_bringing_water/nl_description.json"

    try:
        result = solve_bddl_task(scene_dir, task_json, planner='astar', verbose=True)

        if result.success:
            print(f"\n✓ SUCCESS: A* found path")
            print(f"  Path length: {result.path_length:.2f}m")
            print(f"  Waypoints: {result.num_waypoints}")
            print(f"  Execution time: {result.execution_time:.3f}s")
        else:
            print(f"\n✗ FAILED: {result.error_message}")

        return result.success

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rrt_planning():
    """Test 4: Solve with RRT planner"""
    print("\n" + "=" * 70)
    print("TEST 4: Solve with RRT Planner")
    print("=" * 70)

    scene_dir = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    task_json = "../task_dataset/01_bringing_water/nl_description.json"

    try:
        result = solve_bddl_task(scene_dir, task_json, planner='rrt', verbose=True, max_iterations=5000)

        if result.success:
            print(f"\n✓ SUCCESS: RRT found path")
            print(f"  Path length: {result.path_length:.2f}m")
            print(f"  Waypoints: {result.num_waypoints}")
            print(f"  Execution time: {result.execution_time:.3f}s")
        else:
            print(f"\n⚠ FAILED (expected for RRT): {result.error_message}")

        return True  # RRT failure is acceptable

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multi_planner_comparison():
    """Test 5: Compare multiple planners"""
    print("\n" + "=" * 70)
    print("TEST 5: Multi-Planner Comparison")
    print("=" * 70)

    scene_dir = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    task_json = "../task_dataset/01_bringing_water/nl_description.json"

    try:
        solver = UnifiedTaskSolver(scene_dir, task_json, verbose=False)

        # Test multiple planners
        planners_to_test = ['astar', 'rrt', 'rrt_star']

        results = {}
        for planner in planners_to_test:
            print(f"\nTesting {planner}...")
            result = solver.solve(planner)
            results[planner] = result

        # Print comparison
        print("\n" + "-" * 70)
        print("COMPARISON")
        print("-" * 70)
        print(f"{'Planner':<15} {'Status':<10} {'Length (m)':<12} {'Waypoints':<12} {'Time (s)'}")
        print("-" * 70)

        for planner, result in results.items():
            status = "✓ SUCCESS" if result.success else "✗ FAILED"
            length = f"{result.path_length:.2f}" if result.success else "N/A"
            waypoints = str(result.num_waypoints) if result.success else "N/A"
            time_str = f"{result.execution_time:.3f}"

            print(f"{planner:<15} {status:<10} {length:<12} {waypoints:<12} {time_str}")

        # At least one planner should succeed
        any_success = any(r.success for r in results.values())

        if any_success:
            print(f"\n✓ SUCCESS: At least one planner succeeded")
        else:
            print(f"\n✗ FAILED: All planners failed")

        return any_success

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("=" * 70)
    print("BDDL NL INTEGRATION - END-TO-END TESTS")
    print("=" * 70)

    tests = [
        ("Parse and Resolve", test_parse_and_resolve),
        ("Environment Creation", test_environment_creation),
        ("A* Planning", test_astar_planning),
        ("RRT Planning", test_rrt_planning),
        ("Multi-Planner Comparison", test_multi_planner_comparison),
    ]

    results = {}

    for test_name, test_fn in tests:
        try:
            results[test_name] = test_fn()
        except Exception as e:
            print(f"\n✗ TEST '{test_name}' CRASHED: {e}")
            results[test_name] = False

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:<30} {status}")

    total = len(results)
    passed = sum(results.values())

    print("-" * 70)
    print(f"Total: {passed}/{total} tests passed ({100 * passed / total:.1f}%)")
    print("=" * 70)

    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
