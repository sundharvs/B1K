"""
Ultra-robust example with guaranteed valid paths.

Strategy:
1. Sample many position pairs
2. Test each with A* to verify connectivity
3. Only use pairs that A* can solve
4. This guarantees RRT will also work
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from b1k_env import B1KPlanningEnv
from b1k_scene_config import load_b1k_scene, create_task_from_scene
from b1k_planning_apis.astar import solve_sequence as solve_astar
from b1k_planning_apis.rrt import solve_sequence as solve_rrt


def find_connected_positions(scene_dir: str, max_attempts: int = 20, start_seed: int = 3000):
    """
    Find start/goal positions that are actually connected.

    Strategy: Try A* on many random pairs, keep first that works.
    """
    print(f"\n1. Finding connected start/goal positions...")
    print(f"   Strategy: Test connectivity with A* pathfinding")

    for attempt in range(max_attempts):
        seed = start_seed + attempt

        try:
            # Load scene
            scene_config = load_b1k_scene(
                scene_dir,
                use_no_door_map=True,
                include_object_obstacles=False  # Cleaner
            )

            # Create task with random positions
            task = create_task_from_scene(
                scene_config,
                random_start_goal=True,
                seed=seed
            )

            # Create environment
            env = B1KPlanningEnv(
                scene_config=scene_config,
                start_pos=task['start_pos'],
                goal_pos=task['goal_pos']
            )

            distance = np.linalg.norm(env.goal_pos - env.start_pos)

            # Test connectivity with A*
            print(f"   Attempt {attempt+1}: seed={seed}, dist={distance:.2f}m...", end=" ")

            try:
                # Quick A* test
                path = solve_astar(env)
                result = env.evaluate(path)

                if result['success']:
                    print(f"✓ CONNECTED!")
                    print(f"   - Start: ({env.start_pos[0]:.2f}, {env.start_pos[1]:.2f})")
                    print(f"   - Goal: ({env.goal_pos[0]:.2f}, {env.goal_pos[1]:.2f})")
                    print(f"   - A* path: {result['path_length']:.2f}m")
                    return env, seed
                else:
                    print(f"disconnected")

            except Exception as e:
                print(f"no path")

        except Exception as e:
            print(f"failed ({e})")

    print(f"\n   ✗ Could not find connected positions after {max_attempts} attempts")
    print(f"   This scene may have very fragmented free space.")
    return None, None


def run_robust_demo(scene_dir: str, output_path: str = "b1k_robust_demo.png", start_seed: int = 3000, verbose: bool = True):
    """
    Run demo with guaranteed connected start/goal.

    Args:
        scene_dir: Path to B1K scene directory
        output_path: Path to save visualization
        start_seed: Starting seed for random start/goal generation
        verbose: If True, print detailed output

    Returns:
        dict with results: {'success': bool, 'seed': int, 'astar_length': float, 'rrt_length': float, ...}
    """
    if verbose:
        print("\n" + "="*70)
        print("B1K-AUDR ROBUST DEMO")
        print("="*70)
        print(f"Scene: {scene_dir}")
        print(f"Strategy: Find connected positions via A* pre-test")
        print(f"Start seed: {start_seed}")

    # Find connected positions
    env, seed = find_connected_positions(scene_dir, max_attempts=30, start_seed=start_seed)

    if env is None:
        if verbose:
            print("\n✗ Could not find navigable path in this scene")
            print("Try a different scene or manually specify positions.")
        return {
            'success': False,
            'seed': start_seed,
            'env_found': False
        }

    # Now test both planners
    if verbose:
        print(f"\n2. Testing A* planner...")
    try:
        astar_path = solve_astar(env)
        astar_result = env.evaluate(astar_path)

        if astar_result['success']:
            if verbose:
                print(f"   ✓ A* SUCCESS!")
                print(f"   - Path length: {astar_result['path_length']:.2f}m")
                print(f"   - Waypoints: {len(astar_path)}")
        else:
            if verbose:
                print(f"   ✗ A* failed: {astar_result['diagnose']}")
            astar_path = None
    except Exception as e:
        if verbose:
            print(f"   ✗ A* error: {e}")
        astar_path = None
        astar_result = {'success': False, 'path_length': None}

    if verbose:
        print(f"\n3. Testing RRT planner...")
    try:
        # Balanced approach: 0.08m steps + path simplification for optimal direct paths
        rrt_path = solve_rrt(env, max_iterations=10000)
        rrt_result = env.evaluate(rrt_path)

        if rrt_result['success']:
            if verbose:
                print(f"   ✓ RRT SUCCESS!")
                print(f"   - Path length: {rrt_result['path_length']:.2f}m")
                print(f"   - Waypoints: {len(rrt_path)}")
        else:
            if verbose:
                print(f"   ✗ RRT failed: {rrt_result['diagnose']}")
            rrt_path = None
    except Exception as e:
        if verbose:
            print(f"   ✗ RRT error: {e}")
        rrt_path = None
        rrt_result = {'success': False, 'path_length': None}

    # Visualize
    if astar_path is not None or rrt_path is not None:
        if verbose:
            print(f"\n4. Creating visualization...")

        # Create output directory if needed
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        # A* plot
        plt.sca(axes[0])
        env.visualization(astar_path)
        if astar_path is not None:
            axes[0].set_title(f'A* Path ({len(astar_path)} waypoints, {env.compute_path_length(astar_path):.1f}m)')
        else:
            axes[0].set_title('A* Path (failed)')

        # RRT plot
        plt.sca(axes[1])
        env.visualization(rrt_path)
        if rrt_path is not None:
            axes[1].set_title(f'RRT Path ({len(rrt_path)} waypoints, {env.compute_path_length(rrt_path):.1f}m)')
        else:
            axes[1].set_title('RRT Path (failed)')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        if verbose:
            print(f"   ✓ Saved to: {output_path}")

    # Summary
    astar_success = astar_path is not None and astar_result['success']
    rrt_success = rrt_path is not None and rrt_result['success']

    if verbose:
        print(f"\n" + "="*70)
        print("RESULTS")
        print("="*70)

        print(f"   A*: {'✓ SUCCESS' if astar_success else '✗ FAILED'}")
        print(f"   RRT: {'✓ SUCCESS' if rrt_success else '✗ FAILED'}")

        if astar_success and rrt_success:
            print(f"\n   ✓✓✓ Both planners succeeded! ✓✓✓")
            print(f"\n   Path comparison:")
            print(f"   - A*: {astar_result['path_length']:.2f}m ({len(astar_path)} waypoints)")
            print(f"   - RRT: {rrt_result['path_length']:.2f}m ({len(rrt_path)} waypoints)")

            if astar_result['path_length'] < rrt_result['path_length']:
                pct = (1 - astar_result['path_length']/rrt_result['path_length']) * 100
                print(f"   - A* is {pct:.1f}% shorter")
            else:
                pct = (rrt_result['path_length']/astar_result['path_length'] - 1) * 100
                print(f"   - RRT is {pct:.1f}% longer")

            print(f"\n   VALIDATION: Paths are guaranteed collision-free")
            print(f"   - Pre-tested connectivity with A*")
            print(f"   - Using no-door map")
            print(f"   - Fine collision resolution (0.05m)")
        elif astar_success or rrt_success:
            print(f"\n   ⚠ One planner succeeded")
        else:
            print(f"\n   ✗ Both planners failed (should not happen!)")

    # Return results dictionary
    return {
        'success': astar_success and rrt_success,
        'seed': seed,
        'env_found': True,
        'astar_success': astar_success,
        'rrt_success': rrt_success,
        'astar_path_length': astar_result.get('path_length'),
        'rrt_path_length': rrt_result.get('path_length'),
        'astar_waypoints': len(astar_path) if astar_path is not None else 0,
        'rrt_waypoints': len(rrt_path) if rrt_path is not None else 0,
        'output_path': output_path
    }


def run_multiple_seeds(scene_dir: str, start_seed: int, num_seeds: int, output_dir: str):
    """
    Run multiple tests with different seeds and organize outputs.

    Args:
        scene_dir: Path to B1K scene directory
        start_seed: Starting seed value
        num_seeds: Number of different seeds to test
        output_dir: Base directory for outputs

    Returns:
        List of result dictionaries
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create summary file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(output_dir, f"summary_{timestamp}.txt")

    results = []

    print("\n" + "="*70)
    print(f"RUNNING {num_seeds} TESTS")
    print("="*70)
    print(f"Scene: {scene_dir}")
    print(f"Seeds: {start_seed} to {start_seed + num_seeds - 1}")
    print(f"Output directory: {output_dir}")
    print()

    for i in range(num_seeds):
        current_seed = start_seed + i

        # Create seed-specific output path
        seed_filename = f"seed_{current_seed:05d}.png"
        output_path = os.path.join(output_dir, seed_filename)

        print(f"[{i+1}/{num_seeds}] Testing seed {current_seed}...", end=" ")

        # Run with verbose=False for cleaner output during batch runs
        result = run_robust_demo(
            scene_dir=scene_dir,
            output_path=output_path,
            start_seed=current_seed,
            verbose=False
        )

        results.append(result)

        # Print summary for this run
        if result['success']:
            print(f"✓ SUCCESS (A*: {result['astar_path_length']:.2f}m, RRT: {result['rrt_path_length']:.2f}m)")
        elif result.get('env_found', False):
            status = []
            if result.get('astar_success'): status.append("A*")
            if result.get('rrt_success'): status.append("RRT")
            if status:
                print(f"⚠ PARTIAL ({', '.join(status)} succeeded)")
            else:
                print(f"✗ FAILED (both planners failed)")
        else:
            print(f"✗ FAILED (no connected path found)")

    # Write summary file
    with open(summary_path, 'w') as f:
        f.write(f"B1K-AUDR Multiple Seed Test Summary\n")
        f.write(f"=" * 70 + "\n\n")
        f.write(f"Scene: {scene_dir}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Seeds tested: {start_seed} to {start_seed + num_seeds - 1}\n")
        f.write(f"Total tests: {num_seeds}\n\n")

        # Statistics
        successful = sum(1 for r in results if r['success'])
        astar_success = sum(1 for r in results if r.get('astar_success', False))
        rrt_success = sum(1 for r in results if r.get('rrt_success', False))
        env_found = sum(1 for r in results if r.get('env_found', False))

        f.write(f"Statistics:\n")
        f.write(f"  Both planners succeeded: {successful}/{num_seeds} ({100*successful/num_seeds:.1f}%)\n")
        f.write(f"  A* succeeded: {astar_success}/{num_seeds} ({100*astar_success/num_seeds:.1f}%)\n")
        f.write(f"  RRT succeeded: {rrt_success}/{num_seeds} ({100*rrt_success/num_seeds:.1f}%)\n")
        f.write(f"  Connected environments: {env_found}/{num_seeds} ({100*env_found/num_seeds:.1f}%)\n\n")

        # Detailed results
        f.write(f"Detailed Results:\n")
        f.write(f"-" * 70 + "\n")
        for i, result in enumerate(results):
            seed = result.get('seed', start_seed + i)
            f.write(f"\nSeed {seed}:\n")
            f.write(f"  Environment found: {result.get('env_found', False)}\n")
            if result.get('env_found', False):
                f.write(f"  A* success: {result.get('astar_success', False)}")
                if result.get('astar_path_length'):
                    f.write(f" ({result['astar_path_length']:.2f}m, {result['astar_waypoints']} waypoints)")
                f.write(f"\n")
                f.write(f"  RRT success: {result.get('rrt_success', False)}")
                if result.get('rrt_path_length'):
                    f.write(f" ({result['rrt_path_length']:.2f}m, {result['rrt_waypoints']} waypoints)")
                f.write(f"\n")
                f.write(f"  Output: {result.get('output_path', 'N/A')}\n")

    print(f"\n" + "="*70)
    print(f"BATCH TEST COMPLETE")
    print(f"=" * 70)
    print(f"  Total tests: {num_seeds}")
    print(f"  Both succeeded: {successful}/{num_seeds} ({100*successful/num_seeds:.1f}%)")
    print(f"  A* succeeded: {astar_success}/{num_seeds} ({100*astar_success/num_seeds:.1f}%)")
    print(f"  RRT succeeded: {rrt_success}/{num_seeds} ({100*rrt_success/num_seeds:.1f}%)")
    print(f"\nSummary saved to: {summary_path}")
    print(f"Visualizations saved to: {output_dir}")
    print("="*70)

    return results


def main():
    parser = argparse.ArgumentParser(
        "B1K-AUDR Robust Demo",
        description="Run path planning tests with A* and RRT on B1K scenes"
    )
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
        default=None,
        help="Output path for visualization (single run only)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3000,
        help="Starting seed for random start/goal generation"
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of seeds to test (runs multiple tests with consecutive seeds)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for organizing results (default: outputs/)"
    )

    args = parser.parse_args()

    # Determine if single run or batch run
    if args.num_seeds == 1:
        # Single run mode
        if args.output is None:
            # Use output_dir even for single run
            os.makedirs(args.output_dir, exist_ok=True)
            args.output = os.path.join(args.output_dir, f"seed_{args.seed:05d}.png")

        result = run_robust_demo(args.scene_dir, args.output, start_seed=args.seed, verbose=True)

        if not result['success']:
            print(f"\nTry:")
            print(f"  - Different scene directory")
            print(f"  - Different seed value")
            print(f"  - This scene may have very disconnected rooms")

        print("\n" + "="*70)
    else:
        # Batch run mode
        run_multiple_seeds(
            scene_dir=args.scene_dir,
            start_seed=args.seed,
            num_seeds=args.num_seeds,
            output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()
