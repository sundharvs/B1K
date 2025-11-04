#!/usr/bin/env python3
"""
Batch Testing Script for BDDL Navigation Framework

Runs multiple BDDL NL tasks through the framework and generates a comprehensive report.
Tests the hybrid planner (MILP + RRT/A*) on various navigation tasks.

Usage:
    python batch_test_framework.py --num-tasks 5 --planner hybrid
    python batch_test_framework.py --task-list 1,2,3,4,5 --output results.json
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import datetime

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from run_bddl_framework import BDDLNavigationFramework, FrameworkResult


@dataclass
class BatchTestResult:
    """Result from batch testing"""
    task_id: str
    task_name: str
    planner_used: str
    success: bool
    planning_time: float
    path_length: float
    num_waypoints: int
    error_message: str
    timestamp: str


class BatchTester:
    """Batch testing manager for BDDL navigation tasks"""

    def __init__(
        self,
        task_dataset_dir: str = "../task_dataset",
        scene_dir: str = "/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int",
        verbose: bool = True
    ):
        """
        Initialize batch tester.

        Args:
            task_dataset_dir: Directory containing BDDL NL task files
            scene_dir: Directory containing scene data
            verbose: Print progress messages
        """
        self.task_dataset_dir = Path(task_dataset_dir)
        self.scene_dir = scene_dir
        self.verbose = verbose

        # Initialize framework
        self.framework = BDDLNavigationFramework(
            scene_dir=scene_dir,
            task_dataset_dir=str(self.task_dataset_dir),
            use_llm=False,  # Disable LLM for batch testing
            verbose=False  # Disable verbose for cleaner output
        )

    def discover_tasks(self, limit: int = None) -> List[Path]:
        """
        Discover BDDL NL tasks in dataset directory.

        Args:
            limit: Maximum number of tasks to return

        Returns:
            List of paths to nl_description.json files
        """
        tasks = []

        # Find all task directories
        for task_dir in sorted(self.task_dataset_dir.iterdir()):
            if task_dir.is_dir():
                nl_desc = task_dir / "nl_description.json"
                if nl_desc.exists():
                    tasks.append(nl_desc)

                    if limit and len(tasks) >= limit:
                        break

        return tasks

    def run_single_task(
        self,
        task_path: Path,
        planner: str = 'hybrid',
        **planner_params
    ) -> BatchTestResult:
        """
        Run a single task and collect results.

        Args:
            task_path: Path to nl_description.json
            planner: Planner to use
            **planner_params: Additional planner parameters

        Returns:
            BatchTestResult
        """
        task_path = Path(task_path)  # Ensure it's a Path object
        task_id = task_path.parent.name
        task_name = task_id.split('_', 1)[1] if '_' in task_id else task_id

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Testing: {task_id} - {task_name}")
            print(f"{'='*70}")

        start_time = time.time()

        try:
            # Run framework
            result = self.framework.process_single_task(
                task_json_path=str(task_path),
                force_planner=planner,
                **planner_params
            )

            planning_time = time.time() - start_time

            # Create batch result
            batch_result = BatchTestResult(
                task_id=task_id,
                task_name=task_name,
                planner_used=result.planner_used,
                success=result.success,
                planning_time=planning_time,
                path_length=result.path_length if result.path_length else 0.0,
                num_waypoints=len(result.path) if result.path is not None else 0,
                error_message=result.error_message if result.error_message else "",
                timestamp=datetime.datetime.now().isoformat()
            )

            if self.verbose:
                status = "✓ SUCCESS" if batch_result.success else "✗ FAILED"
                print(f"\nResult: {status}")
                print(f"  Time: {planning_time:.2f}s")
                print(f"  Path length: {batch_result.path_length:.2f}m")
                print(f"  Waypoints: {batch_result.num_waypoints}")
                if not batch_result.success:
                    print(f"  Error: {batch_result.error_message[:100]}")

            return batch_result

        except Exception as e:
            planning_time = time.time() - start_time

            if self.verbose:
                print(f"\n✗ EXCEPTION: {e}")

            return BatchTestResult(
                task_id=task_id,
                task_name=task_name,
                planner_used=planner,
                success=False,
                planning_time=planning_time,
                path_length=0.0,
                num_waypoints=0,
                error_message=f"Exception: {str(e)}",
                timestamp=datetime.datetime.now().isoformat()
            )

    def run_batch(
        self,
        num_tasks: int = 5,
        task_ids: List[int] = None,
        planner: str = 'hybrid',
        **planner_params
    ) -> List[BatchTestResult]:
        """
        Run batch of tasks.

        Args:
            num_tasks: Number of tasks to run (if task_ids not specified)
            task_ids: Specific task IDs to run (e.g., [1, 2, 3])
            planner: Planner to use
            **planner_params: Additional planner parameters

        Returns:
            List of BatchTestResult
        """
        # Discover tasks
        if task_ids:
            # Load specific tasks
            tasks = []
            for task_id in task_ids:
                task_dir = self.task_dataset_dir / f"{task_id:02d}_*"
                matching = list(self.task_dataset_dir.glob(f"{task_id:02d}_*"))
                if matching:
                    nl_desc = matching[0] / "nl_description.json"
                    if nl_desc.exists():
                        tasks.append(nl_desc)
        else:
            # Discover first N tasks
            tasks = self.discover_tasks(limit=num_tasks)

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"BATCH TEST - {len(tasks)} tasks with {planner.upper()} planner")
            print(f"{'='*70}")

        results = []

        for task_path in tasks:
            result = self.run_single_task(task_path, planner, **planner_params)
            results.append(result)

        return results

    def generate_report(
        self,
        results: List[BatchTestResult],
        output_file: str = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive report from batch results.

        Args:
            results: List of batch test results
            output_file: Optional path to save JSON report

        Returns:
            Dictionary containing report data
        """
        # Compute statistics
        total_tasks = len(results)
        successful_tasks = sum(1 for r in results if r.success)
        failed_tasks = total_tasks - successful_tasks
        success_rate = (successful_tasks / total_tasks * 100) if total_tasks > 0 else 0

        total_time = sum(r.planning_time for r in results)
        avg_time = total_time / total_tasks if total_tasks > 0 else 0

        successful_paths = [r for r in results if r.success]
        avg_path_length = (sum(r.path_length for r in successful_paths) / len(successful_paths)
                          if successful_paths else 0)

        # Build report
        report = {
            'summary': {
                'total_tasks': total_tasks,
                'successful': successful_tasks,
                'failed': failed_tasks,
                'success_rate': f"{success_rate:.1f}%",
                'total_time': f"{total_time:.2f}s",
                'avg_time_per_task': f"{avg_time:.2f}s",
                'avg_path_length': f"{avg_path_length:.2f}m",
                'timestamp': datetime.datetime.now().isoformat()
            },
            'results': [asdict(r) for r in results]
        }

        # Print summary
        if self.verbose:
            print(f"\n{'='*70}")
            print("BATCH TEST SUMMARY")
            print(f"{'='*70}")
            print(f"Total tasks:      {total_tasks}")
            print(f"Successful:       {successful_tasks} ({success_rate:.1f}%)")
            print(f"Failed:           {failed_tasks}")
            print(f"Total time:       {total_time:.2f}s")
            print(f"Avg time/task:    {avg_time:.2f}s")
            print(f"Avg path length:  {avg_path_length:.2f}m")
            print(f"\nDetailed Results:")
            print(f"{'-'*70}")

            for r in results:
                status = "✓" if r.success else "✗"
                print(f"{status} {r.task_id:30s} | {r.planning_time:6.2f}s | "
                      f"{r.path_length:7.2f}m | {r.num_waypoints:3d} pts")

            print(f"{'='*70}\n")

        # Save to file if requested
        if output_file:
            output_path = Path(output_file)
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)

            if self.verbose:
                print(f"Report saved to: {output_path}")

        return report


def main():
    """Main entry point for batch testing"""
    parser = argparse.ArgumentParser(
        description="Batch test BDDL navigation framework on multiple tasks"
    )

    parser.add_argument(
        "--num-tasks",
        type=int,
        default=5,
        help="Number of tasks to test (default: 5)"
    )

    parser.add_argument(
        "--task-list",
        type=str,
        help="Comma-separated list of task IDs (e.g., '1,2,3,4,5')"
    )

    parser.add_argument(
        "--planner",
        type=str,
        default="hybrid",
        choices=['hybrid', 'astar', 'rrt', 'milp', 'rrt_star'],
        help="Planner to use (default: hybrid)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="batch_test_results.json",
        help="Output JSON file for results"
    )

    parser.add_argument(
        "--task-dataset",
        type=str,
        default="../task_dataset",
        help="Path to task dataset directory"
    )

    parser.add_argument(
        "--scene",
        type=str,
        default="/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int",
        help="Path to scene directory"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    # Parse task list if provided
    task_ids = None
    if args.task_list:
        task_ids = [int(x.strip()) for x in args.task_list.split(',')]

    # Create batch tester
    tester = BatchTester(
        task_dataset_dir=args.task_dataset,
        scene_dir=args.scene,
        verbose=not args.quiet
    )

    # Run batch test
    results = tester.run_batch(
        num_tasks=args.num_tasks,
        task_ids=task_ids,
        planner=args.planner
    )

    # Generate report
    report = tester.generate_report(results, output_file=args.output)

    # Return success if any tasks succeeded
    success_rate = float(report['summary']['success_rate'].rstrip('%'))
    return 0 if success_rate > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
