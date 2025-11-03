"""
Simple example demonstrating B1K-AUDR integration usage.

This script shows how to:
1. Load a B1K scene
2. Create a planning environment
3. Run different planners (A*, RRT)
4. Visualize results
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure imports work
sys.path.insert(0, str(Path(__file__).parent))

from b1k_env import create_b1k_planning_env
from b1k_planning_apis.astar import solve_sequence as solve_astar
from b1k_planning_apis.rrt import solve_sequence as solve_rrt
from b1k_planning_apis.straight_line import solve_sequence as solve_straight_line


def example_1_basic_usage(scene_dir: str, seed: int = 42):
    """Example 1: Basic environment creation and planning"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Usage")
    print("="*70)

    # Create environment with random start/goal
    print("\n1. Creating environment with random start/goal...")
    print(f"   Using seed: {seed}")
    try:
        env = create_b1k_planning_env(
            scene_dir=scene_dir,
            random_start_goal=True,
            seed=seed,
            include_object_obstacles=True,
            furniture_only=True
        )

        print(f"   ✓ Environment created")
        print(f"   - Scene: {env.scene_config.scene_name}")
        print(f"   - Start: ({env.start_pos[0]:.2f}, {env.start_pos[1]:.2f})")
        print(f"   - Goal: ({env.goal_pos[0]:.2f}, {env.goal_pos[1]:.2f})")

        # Calculate distance
        distance = np.linalg.norm(env.goal_pos - env.start_pos)
        print(f"   - Distance: {distance:.2f} meters")
        print(f"   - Obstacles: {len(env.obstacles)}")
        print(f"   - Map size: {env._binary_map.shape}")
        print(f"   - Map bounds: x=[{env.x_min:.1f}, {env.x_max:.1f}], y=[{env.y_min:.1f}, {env.y_max:.1f}]")

    except ValueError as e:
        print(f"   ✗ Failed to create environment: {e}")
        print(f"   This scene may have very few navigable areas.")
        return None

    # Test collision checking
    print("\n2. Testing collision checking...")
    start_free = env.is_navigable(env.start_pos)
    goal_free = env.is_navigable(env.goal_pos)
    print(f"   - Start position navigable: {start_free} ✓" if start_free else f"   - Start position navigable: {start_free} ✗")
    print(f"   - Goal position navigable: {goal_free} ✓" if goal_free else f"   - Goal position navigable: {goal_free} ✗")

    if not start_free or not goal_free:
        print(f"   ⚠ WARNING: Positions not navigable - planning will fail!")
        return env

    # Try straight line (will likely fail due to obstacles)
    print("\n3. Testing straight-line path...")
    simple_path = solve_straight_line(env)
    result = env.evaluate(simple_path)
    print(f"   - Success: {result['success']}")
    print(f"   - Diagnose: {result['diagnose']}")

    return env


def example_2_astar_planning(env):
    """Example 2: A* path planning"""
    print("\n" + "="*70)
    print("EXAMPLE 2: A* Path Planning")
    print("="*70)

    print("\n1. Running A* planner...")
    try:
        path = solve_astar(env)
        print(f"   ✓ A* completed")
        print(f"   - Path shape: {path.shape}")
        print(f"   - Number of waypoints: {len(path)}")

        # Evaluate
        print("\n2. Evaluating path...")
        result = env.evaluate(path)
        print(f"   - Success: {result['success']}")
        if result['success']:
            print(f"   - Path length: {result['path_length']:.2f} meters")
        else:
            print(f"   - Error: {result['diagnose']}")

        return path, result['success']

    except Exception as e:
        print(f"   ✗ A* failed: {e}")
        return None, False


def example_3_rrt_planning(env):
    """Example 3: RRT path planning"""
    print("\n" + "="*70)
    print("EXAMPLE 3: RRT Path Planning")
    print("="*70)

    print("\n1. Running RRT planner...")
    try:
        path = solve_rrt(
            env,
            max_iterations=3000,
            step_size=0.5,
            goal_bias=0.1
        )
        print(f"   ✓ RRT completed")
        print(f"   - Path shape: {path.shape}")
        print(f"   - Number of waypoints: {len(path)}")

        # Evaluate
        print("\n2. Evaluating path...")
        result = env.evaluate(path)
        print(f"   - Success: {result['success']}")
        if result['success']:
            print(f"   - Path length: {result['path_length']:.2f} meters")
        else:
            print(f"   - Error: {result['diagnose']}")

        return path, result['success']

    except Exception as e:
        print(f"   ✗ RRT failed: {e}")
        import traceback
        traceback.print_exc()
        return None, False


def example_4_visualization(env, astar_path, rrt_path, output_file="/tmp/b1k_example_paths.png"):
    """Example 4: Visualizing results"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Visualization")
    print("="*70)

    print("\n1. Creating comparison visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Plot A* result
    plt.sca(axes[0])
    env.visualization(astar_path)
    if astar_path is not None:
        path_len = env.compute_path_length(astar_path)
        axes[0].set_title(f'A* Path (length: {path_len:.2f}m, waypoints: {len(astar_path)})')
    else:
        axes[0].set_title('A* Path (failed)')

    # Plot RRT result
    plt.sca(axes[1])
    env.visualization(rrt_path)
    if rrt_path is not None:
        path_len = env.compute_path_length(rrt_path)
        axes[1].set_title(f'RRT Path (length: {path_len:.2f}m, waypoints: {len(rrt_path)})')
    else:
        axes[1].set_title('RRT Path (failed)')

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"   ✓ Visualization saved to: {output_file}")


def example_5_audr_format(env):
    """Example 5: Show AUDR-compatible format"""
    print("\n" + "="*70)
    print("EXAMPLE 5: AUDR-Compatible Format")
    print("="*70)

    print("\n1. Task Description (for LLM prompt):")
    print("-" * 70)
    print(env.description)
    print("-" * 70)

    print("\n2. Environment API (for LLM prompt):")
    print(f"   {env.get_env_api_description()}")

    print("\n3. Obstacle format (AUDR style):")
    if len(env.obstacles) > 0:
        print(f"   Total obstacles: {len(env.obstacles)}")
        print(f"   First 5 obstacles:")
        for i, (obs_type, x, y, r) in enumerate(env.obstacles[:5]):
            type_str = "circle" if obs_type == 0 else "square"
            print(f"     [{i}] type={obs_type} ({type_str}), x={x:.2f}, y={y:.2f}, r={r:.2f}")

    print("\n4. Map bounds:")
    print(f"   x: [{env.x_min:.2f}, {env.x_max:.2f}]")
    print(f"   y: [{env.y_min:.2f}, {env.y_max:.2f}]")


def main():
    parser = argparse.ArgumentParser("B1K-AUDR Integration Examples")
    parser.add_argument(
        "scene_dir",
        type=str,
        help="Path to B1K scene directory",
        nargs='?',
        default="/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/b1k_example_paths.png",
        help="Path for visualization output"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling start/goal"
    )

    args = parser.parse_args()

    print("\n" + "#"*70)
    print("# B1K-AUDR Integration Examples")
    print("#"*70)
    print(f"\nScene: {args.scene_dir}")
    print(f"Output: {args.output}")
    print(f"Seed: {args.seed}")

    # Run examples
    env = example_1_basic_usage(args.scene_dir, seed=args.seed)

    if env is None:
        print("\n" + "="*70)
        print("CRITICAL ERROR: Could not create environment")
        print("="*70)
        print("The scene may not have enough navigable space.")
        print("Try a different scene or manually specify start/goal positions.")
        return

    astar_path, astar_success = example_2_astar_planning(env)
    rrt_path, rrt_success = example_3_rrt_planning(env)
    example_4_visualization(env, astar_path, rrt_path, args.output)
    example_5_audr_format(env)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"   A* planner: {'✓ SUCCESS' if astar_success else '✗ FAILED'}")
    print(f"   RRT planner: {'✓ SUCCESS' if rrt_success else '✗ FAILED'}")
    print(f"\n   Visualization: {args.output}")

    if astar_success and rrt_success:
        print(f"\n   ✓✓✓ Both planners succeeded! ✓✓✓")
        print(f"\n   The integration is working correctly.")
    elif astar_success or rrt_success:
        print(f"\n   ⚠ At least one planner succeeded")
        print(f"   The other planner may need different parameters or more iterations.")
    else:
        print(f"\n   ✗ Both planners failed")
        print(f"   Possible issues:")
        print(f"   - Start/goal positions may be in different connected components")
        print(f"   - Environment is too cluttered")
        print(f"   - Try different seed: --seed 123")

    print("\n" + "="*70)


if __name__ == "__main__":
    main()
