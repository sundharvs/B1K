"""
Test suite for B1K-AUDR integration.

Tests all components of the integration pipeline.
"""

import sys
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from b1k_map_parser import parse_b1k_map
from b1k_object_parser import parse_b1k_objects
from b1k_scene_config import load_b1k_scene, create_task_from_scene
from b1k_env import create_b1k_planning_env, B1KPlanningEnv
from b1k_planning_apis.astar import solve_sequence as solve_astar
from b1k_planning_apis.rrt import solve_sequence as solve_rrt
from b1k_planning_apis.straight_line import solve_sequence as solve_straight_line


def test_map_parser(scene_dir: str):
    """Test map parsing functionality"""
    print("\n" + "="*60)
    print("TEST 1: Map Parser")
    print("="*60)

    map_path = Path(scene_dir) / "layout" / "floor_trav_0.png"

    if not map_path.exists():
        print(f"❌ Map file not found: {map_path}")
        return False

    try:
        map_info = parse_b1k_map(str(map_path), method='circles', min_obstacle_area=200)

        print(f"✓ Map loaded successfully")
        print(f"  - Map size: {map_info.map_size_pixels}")
        print(f"  - Bounds: x=[{map_info.x_min:.1f}, {map_info.x_max:.1f}], "
              f"y=[{map_info.y_min:.1f}, {map_info.y_max:.1f}]")
        print(f"  - Resolution: {map_info.resolution} m/pixel")
        print(f"  - Obstacles extracted: {len(map_info.obstacles_circles)}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_object_parser(scene_dir: str):
    """Test object parsing functionality"""
    print("\n" + "="*60)
    print("TEST 2: Object Parser")
    print("="*60)

    scene_name = Path(scene_dir).name
    json_path = Path(scene_dir) / "json" / f"{scene_name}_best.json"

    if not json_path.exists():
        print(f"❌ JSON file not found: {json_path}")
        return False

    try:
        scene_data = parse_b1k_objects(str(json_path))

        print(f"✓ Objects loaded successfully")
        print(f"  - Scene: {scene_data.scene_name}")
        print(f"  - Total objects: {len(scene_data.objects)}")
        print(f"  - Categories: {len(scene_data.categories)}")
        print(f"  - Sample categories: {sorted(list(scene_data.categories))[:5]}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_scene_config(scene_dir: str):
    """Test scene configuration builder"""
    print("\n" + "="*60)
    print("TEST 3: Scene Configuration")
    print("="*60)

    try:
        scene_config = load_b1k_scene(
            scene_dir,
            floor=0,
            include_object_obstacles=True,
            furniture_only=True
        )

        print(f"✓ Scene configuration created successfully")
        print(f"  - Scene: {scene_config.scene_name}")
        print(f"  - Map obstacles: {len(scene_config.obstacles_from_map)}")
        print(f"  - Object obstacles: {len(scene_config.obstacles_from_objects)}")
        print(f"  - Total obstacles: {len(scene_config.obstacles_combined)}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def find_connected_env(scene_dir: str, max_attempts: int = 30, start_seed: int = 1000):
    """
    Find an environment with connected start/goal positions.

    Uses A* as a connectivity test - only returns environments where A* can find a path.

    Args:
        scene_dir: Path to B1K scene directory
        max_attempts: Maximum number of seeds to try
        start_seed: Starting seed value

    Returns:
        (env, seed) if connected environment found, (None, None) otherwise
    """
    scene_config = load_b1k_scene(
        scene_dir,
        use_no_door_map=True,
        include_object_obstacles=True,
        furniture_only=True
    )

    for attempt in range(max_attempts):
        seed = start_seed + attempt

        # Create task with this seed
        task = create_task_from_scene(scene_config, random_start_goal=True, seed=seed)

        # Create environment
        env = B1KPlanningEnv(
            scene_config=scene_config,
            start_pos=task['start_pos'],
            goal_pos=task['goal_pos']
        )

        # Check if both positions are navigable
        if not env.is_navigable(env.start_pos) or not env.is_navigable(env.goal_pos):
            continue

        # Try A* to verify connectivity
        try:
            path = solve_astar(env)
            result = env.evaluate(path)
            if result['success']:
                # Found connected environment!
                return env, seed
        except:
            # A* failed, try next seed
            continue

    return None, None


def test_environment(scene_dir: str):
    """Test environment creation and API with connected positions"""
    print("\n" + "="*60)
    print("TEST 4: Environment Creation with Connected Path")
    print("="*60)

    try:
        print(f"  Searching for connected start/goal positions...")

        env, seed = find_connected_env(scene_dir, max_attempts=30, start_seed=1000)

        if env is None:
            print(f"❌ Could not find connected positions after 30 attempts")
            print(f"   This scene may have very fragmented free space.")
            return False, None

        print(f"✓ Environment created successfully")
        print(f"  - Seed used: {seed}")
        print(f"  - Start: ({env.start_pos[0]:.2f}, {env.start_pos[1]:.2f})")
        print(f"  - Goal: ({env.goal_pos[0]:.2f}, {env.goal_pos[1]:.2f})")
        print(f"  - Obstacles: {len(env.obstacles)}")
        print(f"  - Positions are CONNECTED (verified with A* pre-test)")

        # Test collision checking
        start_nav = env.is_navigable(env.start_pos)
        goal_nav = env.is_navigable(env.goal_pos)

        print(f"  - Start navigable: {start_nav}")
        print(f"  - Goal navigable: {goal_nav}")

        return True, env
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_straight_line_planner(env):
    """Test straight-line planner"""
    print("\n" + "="*60)
    print("TEST 5: Straight-Line Planner")
    print("="*60)

    try:
        path = solve_straight_line(env)

        print(f"✓ Straight-line planner executed")
        print(f"  - Path shape: {path.shape}")

        # Evaluate
        result = env.evaluate(path)
        print(f"  - Success: {result['success']}")
        print(f"  - Diagnose: {result['diagnose']}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_astar_planner(env):
    """Test A* planner"""
    print("\n" + "="*60)
    print("TEST 6: A* Planner")
    print("="*60)

    try:
        path = solve_astar(env)

        print(f"✓ A* planner executed")
        print(f"  - Path shape: {path.shape}")
        print(f"  - Path length: {env.compute_path_length(path):.2f}m")

        # Evaluate
        result = env.evaluate(path)
        print(f"  - Success: {result['success']}")
        print(f"  - Path length: {result.get('path_length', 'N/A')}")

        if result['success']:
            print(f"✓ A* found valid path!")
        else:
            print(f"⚠️  A* failed: {result['diagnose']}")

        return result['success'], path
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_rrt_planner(env):
    """Test RRT planner with proper collision checking parameters"""
    print("\n" + "="*60)
    print("TEST 7: RRT Planner")
    print("="*60)

    try:
        # Use updated parameters with world-space collision checking
        # step_size=0.05m and collision_resolution=0.005m for accurate checking
        path = solve_rrt(env, max_iterations=10000, step_size=0.05)

        print(f"✓ RRT planner executed")
        print(f"  - Path shape: {path.shape}")
        print(f"  - Path length: {env.compute_path_length(path):.2f}m")
        print(f"  - Waypoints: {len(path)}")

        # Evaluate
        result = env.evaluate(path)
        print(f"  - Success: {result['success']}")
        print(f"  - Path length (validated): {result.get('path_length', 'N/A')}")

        if result['success']:
            print(f"✓ RRT found valid path with world-space collision checking!")
        else:
            print(f"⚠️  RRT failed: {result['diagnose']}")

        return result['success'], path
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_visualization(env, astar_path, rrt_path, output_file="/tmp/b1k_test_viz.png"):
    """Test visualization"""
    print("\n" + "="*60)
    print("TEST 8: Visualization")
    print("="*60)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        # A* visualization
        plt.sca(axes[0])
        env.visualization(astar_path)
        axes[0].set_title("A* Path")

        # RRT visualization
        plt.sca(axes[1])
        env.visualization(rrt_path)
        axes[1].set_title("RRT Path")

        plt.tight_layout()
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        plt.close()

        print(f"✓ Visualization saved to: {output_file}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests(scene_dir: str):
    """Run all tests"""
    print("\n" + "#"*60)
    print("# B1K-AUDR Integration Test Suite")
    print("#"*60)
    print(f"\nScene: {scene_dir}")

    results = {}

    # Test 1: Map parser
    results['map_parser'] = test_map_parser(scene_dir)

    # Test 2: Object parser
    results['object_parser'] = test_object_parser(scene_dir)

    # Test 3: Scene config
    results['scene_config'] = test_scene_config(scene_dir)

    # Test 4: Environment
    env_success, env = test_environment(scene_dir)
    results['environment'] = env_success

    if env is None:
        print("\n❌ Cannot continue tests without environment")
        return results

    # Test 5: Straight-line planner
    results['straight_line'] = test_straight_line_planner(env)

    # Test 6: A* planner
    astar_success, astar_path = test_astar_planner(env)
    results['astar'] = astar_success

    # Test 7: RRT planner
    rrt_success, rrt_path = test_rrt_planner(env)
    results['rrt'] = rrt_success

    # Test 8: Visualization
    if astar_path is not None or rrt_path is not None:
        results['visualization'] = test_visualization(env, astar_path, rrt_path)

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    total = len(results)
    passed = sum(1 for v in results.values() if v)

    for test_name, passed_flag in results.items():
        status = "✓ PASS" if passed_flag else "❌ FAIL"
        print(f"  {test_name:20s}: {status}")

    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.1f}%)")

    if passed == total:
        print("\n✓✓✓ ALL TESTS PASSED! ✓✓✓")
        print("\nNote: A* and RRT tests use CONNECTED start/goal positions")
        print("      found via connectivity pre-test, ensuring valid test scenarios.")
    elif results.get('astar', False) and results.get('rrt', False):
        print("\n✓ Core planning tests (A*, RRT) passed with connected positions")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Test B1K-AUDR integration")
    parser.add_argument("scene_dir", type=str, help="Path to B1K scene directory")
    args = parser.parse_args()

    run_all_tests(args.scene_dir)
