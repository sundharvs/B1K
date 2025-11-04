#!/usr/bin/env python3
"""
Batch Test All 50 BDDL NL Tasks

Tests the integration on all 50 BDDL NL navigation tasks.
Generates a comprehensive report with statistics and analysis.
"""

import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from dataclasses import dataclass, asdict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from unified_task_interface import UnifiedTaskSolver, PlanningResult


@dataclass
class TaskTestResult:
    """Result of testing a single task"""
    task_id: str
    task_name: str
    task_json_path: str
    num_waypoints: int
    resolved_waypoints: int
    planner_results: Dict[str, Dict[str, Any]]
    total_time: float
    any_success: bool


class BatchTester:
    """Batch tester for all BDDL NL tasks"""

    def __init__(
        self,
        scene_dir: str,
        task_dataset_dir: str,
        planners: List[str] = None,
        verbose: bool = True
    ):
        """
        Initialize batch tester.

        Args:
            scene_dir: Path to B1K scene directory
            task_dataset_dir: Path to task dataset directory
            planners: List of planners to test (default: ['astar', 'rrt'])
            verbose: Print progress
        """
        self.scene_dir = scene_dir
        self.task_dataset_dir = Path(task_dataset_dir)
        self.planners = planners or ['astar', 'rrt']
        self.verbose = verbose

        self.results: List[TaskTestResult] = []

    def find_all_tasks(self) -> List[Path]:
        """
        Find all BDDL NL task JSON files.

        Returns:
            List of paths to nl_description.json files
        """
        task_files = []

        for task_dir in sorted(self.task_dataset_dir.iterdir()):
            if task_dir.is_dir():
                nl_desc_path = task_dir / "nl_description.json"
                if nl_desc_path.exists():
                    task_files.append(nl_desc_path)

        return task_files

    def test_task(self, task_json_path: Path) -> TaskTestResult:
        """
        Test a single task with all planners.

        Args:
            task_json_path: Path to task JSON

        Returns:
            TaskTestResult
        """
        task_id = task_json_path.parent.name

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Testing task: {task_id}")
            print(f"{'='*70}")

        start_time = time.time()

        try:
            # Create solver
            solver = UnifiedTaskSolver(
                self.scene_dir,
                str(task_json_path),
                verbose=self.verbose
            )

            summary = solver.get_summary()

            # Test each planner
            planner_results = {}

            for planner_name in self.planners:
                if self.verbose:
                    print(f"\n  Testing {planner_name}...")

                try:
                    result = solver.solve(planner_name, max_iterations=5000)

                    planner_results[planner_name] = {
                        'success': result.success,
                        'path_length': result.path_length,
                        'num_waypoints': result.num_waypoints,
                        'execution_time': result.execution_time,
                        'error_message': result.error_message
                    }

                except Exception as e:
                    planner_results[planner_name] = {
                        'success': False,
                        'path_length': 0.0,
                        'num_waypoints': 0,
                        'execution_time': 0.0,
                        'error_message': str(e)
                    }

            total_time = time.time() - start_time
            any_success = any(r['success'] for r in planner_results.values())

            result = TaskTestResult(
                task_id=task_id,
                task_name=summary['task_name'],
                task_json_path=str(task_json_path),
                num_waypoints=summary['num_waypoints'],
                resolved_waypoints=summary['resolved_positions'],
                planner_results=planner_results,
                total_time=total_time,
                any_success=any_success
            )

            if self.verbose:
                status = "✓ SUCCESS" if any_success else "✗ FAILED"
                print(f"\n  {status} (total time: {total_time:.2f}s)")

            return result

        except Exception as e:
            if self.verbose:
                print(f"\n  ✗ FAILED: {e}")

            return TaskTestResult(
                task_id=task_id,
                task_name="UNKNOWN",
                task_json_path=str(task_json_path),
                num_waypoints=0,
                resolved_waypoints=0,
                planner_results={},
                total_time=time.time() - start_time,
                any_success=False
            )

    def test_all(self) -> List[TaskTestResult]:
        """
        Test all tasks.

        Returns:
            List of TaskTestResult
        """
        task_files = self.find_all_tasks()

        if self.verbose:
            print(f"Found {len(task_files)} tasks to test")

        results = []

        for i, task_file in enumerate(task_files, 1):
            if self.verbose:
                print(f"\n[{i}/{len(task_files)}] ", end="")

            result = self.test_task(task_file)
            results.append(result)

        self.results = results
        return results

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate comprehensive report.

        Args:
            output_path: Optional path to save report

        Returns:
            Report string
        """
        if not self.results:
            return "No results to report"

        # Compute statistics
        total_tasks = len(self.results)
        successful_tasks = sum(1 for r in self.results if r.any_success)
        success_rate = 100 * successful_tasks / total_tasks if total_tasks > 0 else 0

        # Per-planner statistics
        planner_stats = {}
        for planner in self.planners:
            successes = sum(
                1 for r in self.results
                if planner in r.planner_results and r.planner_results[planner]['success']
            )
            planner_stats[planner] = {
                'successes': successes,
                'success_rate': 100 * successes / total_tasks if total_tasks > 0 else 0,
                'avg_path_length': np.mean([
                    r.planner_results[planner]['path_length']
                    for r in self.results
                    if planner in r.planner_results and r.planner_results[planner]['success']
                ]) if successes > 0 else 0,
                'avg_execution_time': np.mean([
                    r.planner_results[planner]['execution_time']
                    for r in self.results
                    if planner in r.planner_results
                ])
            }

        # Generate report
        report_lines = []

        report_lines.append("=" * 80)
        report_lines.append("BDDL NL INTEGRATION - BATCH TEST REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")

        report_lines.append(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Scene: {self.scene_dir}")
        report_lines.append(f"Task Dataset: {self.task_dataset_dir}")
        report_lines.append(f"Planners Tested: {', '.join(self.planners)}")
        report_lines.append("")

        report_lines.append("=" * 80)
        report_lines.append("OVERALL STATISTICS")
        report_lines.append("=" * 80)
        report_lines.append(f"Total Tasks: {total_tasks}")
        report_lines.append(f"Successful Tasks: {successful_tasks} ({success_rate:.1f}%)")
        report_lines.append(f"Failed Tasks: {total_tasks - successful_tasks} ({100 - success_rate:.1f}%)")
        report_lines.append("")

        report_lines.append("=" * 80)
        report_lines.append("PER-PLANNER STATISTICS")
        report_lines.append("=" * 80)

        for planner, stats in planner_stats.items():
            report_lines.append(f"\n{planner.upper()}:")
            report_lines.append(f"  Successes: {stats['successes']}/{total_tasks} ({stats['success_rate']:.1f}%)")
            report_lines.append(f"  Avg Path Length: {stats['avg_path_length']:.2f}m")
            report_lines.append(f"  Avg Execution Time: {stats['avg_execution_time']:.3f}s")

        report_lines.append("")
        report_lines.append("=" * 80)
        report_lines.append("DETAILED RESULTS")
        report_lines.append("=" * 80)
        report_lines.append("")

        # Table header
        header = f"{'Task ID':<25} {'Waypoints':<12} {'Resolved':<10}"
        for planner in self.planners:
            header += f" {planner.upper():<10}"
        report_lines.append(header)
        report_lines.append("-" * 80)

        # Table rows
        for result in self.results:
            row = f"{result.task_id:<25} {result.num_waypoints:<12} {result.resolved_waypoints:<10}"

            for planner in self.planners:
                if planner in result.planner_results:
                    if result.planner_results[planner]['success']:
                        row += f" {'✓':<10}"
                    else:
                        row += f" {'✗':<10}"
                else:
                    row += f" {'-':<10}"

            report_lines.append(row)

        report_lines.append("")
        report_lines.append("=" * 80)

        report = "\n".join(report_lines)

        # Save if requested
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)

            if self.verbose:
                print(f"\nReport saved to: {output_path}")

        return report

    def save_results_json(self, output_path: str):
        """Save results as JSON"""
        data = {
            'scene_dir': self.scene_dir,
            'task_dataset_dir': str(self.task_dataset_dir),
            'planners': self.planners,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': [asdict(r) for r in self.results]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        if self.verbose:
            print(f"Results JSON saved to: {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch Test All BDDL NL Tasks")
    parser.add_argument(
        "--scene",
        type=str,
        default="/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int",
        help="Path to B1K scene directory"
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="../task_dataset",
        help="Path to task dataset directory"
    )
    parser.add_argument(
        "--planners",
        type=str,
        nargs="+",
        default=["astar", "rrt"],
        help="Planners to test"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="batch_test_report.txt",
        help="Output report path"
    )
    parser.add_argument(
        "--json",
        type=str,
        default="batch_test_results.json",
        help="Output JSON path"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )

    args = parser.parse_args()

    # Create tester
    tester = BatchTester(
        scene_dir=args.scene,
        task_dataset_dir=args.tasks,
        planners=args.planners,
        verbose=not args.quiet
    )

    # Run tests
    print("Starting batch tests...")
    results = tester.test_all()

    # Generate report
    report = tester.generate_report(args.output)
    print("\n" + report)

    # Save JSON
    tester.save_results_json(args.json)

    print("\n✓ Batch testing complete!")
