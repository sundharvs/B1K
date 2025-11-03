#!/usr/bin/env python3
"""
BDDL Navigation Framework - Main Runner

Complete pipeline for processing BDDL NL tasks:
1. Parse BDDL NL task
2. Simplify to navigation-only task
3. Intelligently select planner based on constraints
4. Solve with appropriate planner
5. Generate comprehensive reports

Usage:
    # Run single task
    python run_bddl_framework.py --task task_dataset/01_bringing_water/nl_description.json

    # Run all 50 tasks
    python run_bddl_framework.py --all

    # Run with specific scene
    python run_bddl_framework.py --all --scene /path/to/scene
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import numpy as np

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from bddl_nl_task_parser import parse_bddl_nl_task, NavigationTask

# Try to use enhanced simplifier with LLM, fallback to original
try:
    from navigation_task_simplifier_enhanced import EnhancedNavigationTaskSimplifier as NavigationTaskSimplifier
    from navigation_task_simplifier_enhanced import SimplifiedNavigationTask
    ENHANCED_SIMPLIFIER = True
except ImportError:
    from navigation_task_simplifier import NavigationTaskSimplifier, SimplifiedNavigationTask
    ENHANCED_SIMPLIFIER = False

from unified_task_interface import UnifiedTaskSolver, PlanningResult


@dataclass
class FrameworkResult:
    """Complete result from framework pipeline"""
    # Task information
    task_id: str
    task_name: str
    task_json_path: str

    # Simplification results
    simplified_task: Optional[Dict[str, Any]]
    navigation_description: str
    complexity_score: float

    # Planner selection
    recommended_planner: str
    planner_used: str
    selection_reasoning: List[str]

    # Planning results
    planning_success: bool
    path_length: float
    num_waypoints: int
    execution_time: float
    error_message: Optional[str]

    # Constraints
    has_temporal_constraints: bool
    has_spatial_constraints: bool
    has_ordering_constraints: bool
    num_constraints: int

    # Metadata
    total_pipeline_time: float


class BDDLNavigationFramework:
    """
    Complete BDDL Navigation Framework Pipeline

    Pipeline stages:
    1. Parse BDDL NL task
    2. Simplify to navigation-only
    3. Select planner intelligently
    4. Execute planning
    5. Evaluate and report
    """

    def __init__(
        self,
        scene_dir: str,
        task_dataset_dir: str = "../task_dataset",
        verbose: bool = True,
        auto_select_planner: bool = True,
        use_llm: bool = True
    ):
        """
        Initialize framework.

        Args:
            scene_dir: Path to B1K scene directory
            task_dataset_dir: Path to task dataset directory
            verbose: Print progress messages
            auto_select_planner: Automatically select planner based on constraints
            use_llm: Use LLM for constraint analysis (default: True if available)
        """
        self.scene_dir = scene_dir
        self.task_dataset_dir = Path(task_dataset_dir)
        self.verbose = verbose
        self.auto_select_planner = auto_select_planner

        # Initialize simplifier with LLM support if available
        if ENHANCED_SIMPLIFIER:
            self.simplifier = NavigationTaskSimplifier(use_llm=use_llm)
            if verbose and use_llm:
                import os
                if os.environ.get('OPENAI_API_KEY'):
                    print("✓ LLM-enhanced constraint analysis enabled")
                else:
                    print("⚠ OPENAI_API_KEY not set, using keyword-based analysis")
        else:
            self.simplifier = NavigationTaskSimplifier()
            if verbose:
                print("⚠ Using basic keyword-based constraint analysis")

        self.results: List[FrameworkResult] = []

    def find_all_tasks(self) -> List[Path]:
        """Find all BDDL task JSON files"""
        task_files = []

        for task_dir in sorted(self.task_dataset_dir.iterdir()):
            if task_dir.is_dir():
                nl_desc_path = task_dir / "nl_description.json"
                if nl_desc_path.exists():
                    task_files.append(nl_desc_path)

        return task_files

    def process_single_task(
        self,
        task_json_path: Path,
        force_planner: Optional[str] = None
    ) -> FrameworkResult:
        """
        Process a single BDDL task through complete pipeline.

        Args:
            task_json_path: Path to task JSON
            force_planner: Optional planner to force (overrides auto-selection)

        Returns:
            FrameworkResult
        """
        task_json_path = Path(task_json_path)  # Ensure it's a Path object
        task_id = task_json_path.parent.name
        start_time = time.time()

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Processing: {task_id}")
            print(f"{'='*70}")

        try:
            # Stage 1: Parse BDDL task
            if self.verbose:
                print(f"\n[1/4] Parsing BDDL NL task...")

            task = parse_bddl_nl_task(str(task_json_path))

            if self.verbose:
                print(f"  ✓ Parsed: {task.task_name}")
                print(f"  ✓ Waypoints: {len(task.waypoints)}")

            # Stage 2: Simplify to navigation-only
            if self.verbose:
                print(f"\n[2/4] Simplifying to navigation-only task...")

            simplified = self.simplifier.simplify(task)

            if self.verbose:
                # Show analysis method if available
                if hasattr(simplified, 'analysis_method'):
                    print(f"  ✓ Analysis method: {simplified.analysis_method.upper()}")
                print(f"  ✓ Navigation description: {simplified.navigation_nl_description}")
                print(f"  ✓ Constraints: {len(simplified.constraints)}")
                print(f"    - Temporal: {simplified.has_temporal_constraints}")
                print(f"    - Spatial: {simplified.has_spatial_constraints}")
                print(f"    - Ordering: {simplified.has_ordering_constraints}")
                print(f"  ✓ Complexity score: {simplified.complexity_score:.2f}")

            # Stage 3: Select planner
            if self.verbose:
                print(f"\n[3/4] Selecting planner...")

            if force_planner:
                selected_planner = force_planner
                recommended_planner = self.simplifier.recommend_planner(simplified)
                reasoning = [f"User forced planner: {force_planner}"]

                if self.verbose:
                    print(f"  → Forced planner: {selected_planner}")
                    print(f"  (Recommended: {recommended_planner})")
            else:
                recommended_planner = self.simplifier.recommend_planner(simplified)
                selected_planner = recommended_planner
                reasoning = self._get_selection_reasoning(simplified)

                if self.verbose:
                    print(f"  ✓ Selected: {selected_planner.upper()}")
                    for r in reasoning:
                        print(f"    {r}")

            # Stage 4: Execute planning
            if self.verbose:
                print(f"\n[4/4] Executing planning with {selected_planner.upper()}...")

            solver = UnifiedTaskSolver(
                self.scene_dir,
                str(task_json_path),
                verbose=False  # Suppress solver verbosity
            )

            # Set planner parameters based on type
            planner_kwargs = self._get_planner_params(selected_planner, simplified)

            planning_result = solver.solve(selected_planner, **planner_kwargs)

            if self.verbose:
                if planning_result.success:
                    print(f"  ✓ SUCCESS!")
                    print(f"    Path length: {planning_result.path_length:.2f}m")
                    print(f"    Waypoints: {planning_result.num_waypoints}")
                    print(f"    Time: {planning_result.execution_time:.3f}s")
                else:
                    print(f"  ✗ FAILED: {planning_result.error_message}")

            # Create result
            total_time = time.time() - start_time

            result = FrameworkResult(
                task_id=task_id,
                task_name=task.task_name,
                task_json_path=str(task_json_path),
                simplified_task=asdict(simplified),
                navigation_description=simplified.navigation_nl_description,
                complexity_score=simplified.complexity_score,
                recommended_planner=recommended_planner,
                planner_used=selected_planner,
                selection_reasoning=reasoning,
                planning_success=planning_result.success,
                path_length=planning_result.path_length,
                num_waypoints=planning_result.num_waypoints,
                execution_time=planning_result.execution_time,
                error_message=planning_result.error_message,
                has_temporal_constraints=simplified.has_temporal_constraints,
                has_spatial_constraints=simplified.has_spatial_constraints,
                has_ordering_constraints=simplified.has_ordering_constraints,
                num_constraints=len(simplified.constraints),
                total_pipeline_time=total_time
            )

            if self.verbose:
                print(f"\n{'='*70}")
                print(f"Total pipeline time: {total_time:.2f}s")
                print(f"{'='*70}")

            return result

        except Exception as e:
            if self.verbose:
                print(f"\n✗ ERROR: {e}")
                import traceback
                traceback.print_exc()

            total_time = time.time() - start_time

            return FrameworkResult(
                task_id=task_id,
                task_name="UNKNOWN",
                task_json_path=str(task_json_path),
                simplified_task=None,
                navigation_description="",
                complexity_score=0.0,
                recommended_planner="unknown",
                planner_used="none",
                selection_reasoning=[],
                planning_success=False,
                path_length=0.0,
                num_waypoints=0,
                execution_time=0.0,
                error_message=str(e),
                has_temporal_constraints=False,
                has_spatial_constraints=False,
                has_ordering_constraints=False,
                num_constraints=0,
                total_pipeline_time=total_time
            )

    def _get_selection_reasoning(self, simplified: SimplifiedNavigationTask) -> List[str]:
        """Get reasoning for planner selection"""
        reasoning = []

        hard_constraints = [c for c in simplified.constraints if c.severity == 'hard']

        if simplified.has_temporal_constraints:
            reasoning.append("→ Has temporal constraints (requires MILP)")

        if len(hard_constraints) >= 2:
            reasoning.append(f"→ {len(hard_constraints)} hard constraints (MILP beneficial)")

        if simplified.num_waypoints > 3 and simplified.has_ordering_constraints:
            reasoning.append(f"→ {simplified.num_waypoints} ordered waypoints (MILP beneficial)")

        if simplified.complexity_score > 0.5:
            reasoning.append(f"→ High complexity ({simplified.complexity_score:.2f}) (MILP beneficial)")

        if simplified.num_waypoints <= 2 and not simplified.constraints:
            reasoning.append("→ Simple point-to-point (A* efficient)")

        if not reasoning:
            reasoning.append(f"→ Moderate complexity ({simplified.complexity_score:.2f}) (A*/RRT suitable)")

        return reasoning

    def _get_planner_params(self, planner: str, simplified: SimplifiedNavigationTask) -> Dict[str, Any]:
        """Get planner-specific parameters based on task"""
        params = {}

        if planner == 'rrt':
            # More iterations for complex tasks
            if simplified.complexity_score > 0.5:
                params['max_iterations'] = 10000
            else:
                params['max_iterations'] = 5000

        elif planner == 'rrt_star':
            params['max_iterations'] = 10000
            params['rewire_radius'] = 1.5

        elif planner == 'prm':
            # More samples for complex tasks
            if simplified.num_waypoints > 3:
                params['num_samples'] = 1500
            else:
                params['num_samples'] = 1000

        elif planner == 'milp':
            params['method'] = 'gurobi'  # Use Gurobi as primary solver
            params['num_points'] = 50
            params['obstacle_margin'] = 0.2  # Reduced margin to allow tighter navigation

        elif planner == 'hybrid':
            params['method'] = 'hybrid_rrt'  # Hybrid: MILP + RRT
            params['num_points'] = 30  # Fewer points for MILP (coarse planning)
            params['obstacle_margin'] = 0.3  # Can be more relaxed for MILP
            params['motion_planner'] = 'rrt'  # Use RRT for motion planning (better for complex envs)
            params['verbose'] = True

        return params

    def process_all_tasks(
        self,
        force_planner: Optional[str] = None,
        max_tasks: Optional[int] = None
    ) -> List[FrameworkResult]:
        """
        Process all tasks in dataset.

        Args:
            force_planner: Optional planner to force for all tasks
            max_tasks: Optional limit on number of tasks to process

        Returns:
            List of FrameworkResult
        """
        task_files = self.find_all_tasks()

        if max_tasks:
            task_files = task_files[:max_tasks]

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"BDDL NAVIGATION FRAMEWORK - BATCH PROCESSING")
            print(f"{'='*70}")
            print(f"Found {len(task_files)} tasks to process")
            if force_planner:
                print(f"Forcing planner: {force_planner}")
            else:
                print(f"Auto-selecting planners based on constraints")
            print(f"{'='*70}")

        results = []

        for i, task_file in enumerate(task_files, 1):
            if self.verbose:
                print(f"\n[Task {i}/{len(task_files)}]")

            result = self.process_single_task(task_file, force_planner)
            results.append(result)

        self.results = results
        return results

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """Generate comprehensive report"""
        if not self.results:
            return "No results to report"

        lines = []

        # Header
        lines.append("="*80)
        lines.append("BDDL NAVIGATION FRAMEWORK - COMPREHENSIVE REPORT")
        lines.append("="*80)
        lines.append("")
        lines.append(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Scene: {self.scene_dir}")
        lines.append(f"Tasks Processed: {len(self.results)}")
        lines.append("")

        # Overall statistics
        total_tasks = len(self.results)
        successful_tasks = sum(1 for r in self.results if r.planning_success)
        success_rate = 100 * successful_tasks / total_tasks if total_tasks > 0 else 0

        lines.append("="*80)
        lines.append("OVERALL STATISTICS")
        lines.append("="*80)
        lines.append(f"Total Tasks: {total_tasks}")
        lines.append(f"Successful: {successful_tasks} ({success_rate:.1f}%)")
        lines.append(f"Failed: {total_tasks - successful_tasks} ({100 - success_rate:.1f}%)")
        lines.append("")

        # Planner usage statistics
        planner_usage = {}
        for result in self.results:
            planner = result.planner_used
            if planner not in planner_usage:
                planner_usage[planner] = {'total': 0, 'success': 0, 'recommended': 0}
            planner_usage[planner]['total'] += 1
            if result.planning_success:
                planner_usage[planner]['success'] += 1
            if planner == result.recommended_planner:
                planner_usage[planner]['recommended'] += 1

        lines.append("="*80)
        lines.append("PLANNER USAGE & PERFORMANCE")
        lines.append("="*80)

        for planner, stats in sorted(planner_usage.items()):
            success_rate = 100 * stats['success'] / stats['total'] if stats['total'] > 0 else 0
            lines.append(f"\n{planner.upper()}:")
            lines.append(f"  Used: {stats['total']} times")
            lines.append(f"  Recommended: {stats['recommended']} times")
            lines.append(f"  Success rate: {stats['success']}/{stats['total']} ({success_rate:.1f}%)")

        # Constraint analysis
        lines.append("")
        lines.append("="*80)
        lines.append("CONSTRAINT ANALYSIS")
        lines.append("="*80)

        temporal_count = sum(1 for r in self.results if r.has_temporal_constraints)
        spatial_count = sum(1 for r in self.results if r.has_spatial_constraints)
        ordering_count = sum(1 for r in self.results if r.has_ordering_constraints)

        lines.append(f"Tasks with temporal constraints: {temporal_count}")
        lines.append(f"Tasks with spatial constraints: {spatial_count}")
        lines.append(f"Tasks with ordering constraints: {ordering_count}")

        avg_complexity = np.mean([r.complexity_score for r in self.results])
        lines.append(f"\nAverage complexity score: {avg_complexity:.2f}")

        # Detailed results table
        lines.append("")
        lines.append("="*80)
        lines.append("DETAILED RESULTS")
        lines.append("="*80)
        lines.append("")

        header = f"{'Task ID':<30} {'Planner':<8} {'Status':<8} {'Length(m)':<10} {'Time(s)':<8}"
        lines.append(header)
        lines.append("-"*80)

        for result in self.results:
            status = "✓" if result.planning_success else "✗"
            length = f"{result.path_length:.2f}" if result.planning_success else "N/A"
            exec_time = f"{result.execution_time:.2f}"

            row = f"{result.task_id:<30} {result.planner_used:<8} {status:<8} {length:<10} {exec_time:<8}"
            lines.append(row)

        lines.append("")
        lines.append("="*80)

        report = "\n".join(lines)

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
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_tasks': len(self.results),
            'successful_tasks': sum(1 for r in self.results if r.planning_success),
            'results': [asdict(r) for r in self.results]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        if self.verbose:
            print(f"Results JSON saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="BDDL Navigation Framework - Complete Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single task with auto planner selection
  python run_bddl_framework.py --task ../task_dataset/01_bringing_water/nl_description.json

  # Process all tasks
  python run_bddl_framework.py --all

  # Force specific planner
  python run_bddl_framework.py --all --force-planner astar

  # Process first 10 tasks
  python run_bddl_framework.py --all --max-tasks 10

  # Custom scene
  python run_bddl_framework.py --all --scene /path/to/scene
        """
    )

    parser.add_argument(
        "--task",
        type=str,
        help="Path to single BDDL task JSON"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all tasks in dataset"
    )

    parser.add_argument(
        "--scene",
        type=str,
        default="/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int",
        help="Path to B1K scene directory"
    )

    parser.add_argument(
        "--task-dataset",
        type=str,
        default="../task_dataset",
        help="Path to task dataset directory"
    )

    parser.add_argument(
        "--force-planner",
        type=str,
        choices=['astar', 'rrt', 'rrt_star', 'prm', 'milp', 'potential_fields', 'hybrid'],
        help="Force specific planner (disables auto-selection)"
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        help="Maximum number of tasks to process"
    )

    parser.add_argument(
        "--report",
        type=str,
        default="framework_report.txt",
        help="Output report file path"
    )

    parser.add_argument(
        "--json",
        type=str,
        default="framework_results.json",
        help="Output JSON file path"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM constraint analysis (use keyword-based only)"
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.task and not args.all:
        parser.error("Must specify either --task or --all")

    # Create framework
    framework = BDDLNavigationFramework(
        scene_dir=args.scene,
        task_dataset_dir=args.task_dataset,
        verbose=not args.quiet,
        auto_select_planner=(args.force_planner is None),
        use_llm=not args.no_llm
    )

    # Process tasks
    if args.task:
        # Single task
        result = framework.process_single_task(Path(args.task), args.force_planner)

        # Simple summary
        print(f"\n{'='*70}")
        print("RESULT SUMMARY")
        print(f"{'='*70}")
        print(f"Task: {result.task_name}")
        print(f"Planner: {result.planner_used}")
        print(f"Success: {'✓ YES' if result.planning_success else '✗ NO'}")
        if result.planning_success:
            print(f"Path length: {result.path_length:.2f}m")
            print(f"Execution time: {result.execution_time:.3f}s")
        print(f"{'='*70}")

    else:
        # All tasks
        results = framework.process_all_tasks(
            force_planner=args.force_planner,
            max_tasks=args.max_tasks
        )

        # Generate report
        report = framework.generate_report(args.report)
        print("\n" + report)

        # Save JSON
        framework.save_results_json(args.json)

        print(f"\n✓ Processing complete!")
        print(f"  Report: {args.report}")
        print(f"  JSON: {args.json}")


if __name__ == "__main__":
    main()
