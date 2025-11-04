"""
Run Expanded Framework Tests

Tests all planning APIs (A*, RRT, RRT*, PRM, MILP TSP, Potential Fields)
on task variations designed to showcase different planning strategies.
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict
from collections import defaultdict

from nov3_planning_env import create_nov3_planning_env
from llm_code_synthesizer import LLMCodeSynthesizer, SynthesisResult
from custom_nl_task_parser import CustomNLTaskParser


def load_task_variations(tasks_file: str) -> List[Dict]:
    """
    Load task variations from tasks_nl_variations.md.

    Returns:
        List of dicts with 'id', 'description', 'expected_apis'
    """
    with open(tasks_file, 'r') as f:
        content = f.read()

    tasks = []

    # Pattern to match task blocks
    pattern = r'#Task (\d+)\n(.+?)(?:\*\*Expected APIs\*\*:\s*(.+?))?(?=\n#Task|\n---|\Z)'

    for match in re.finditer(pattern, content, re.DOTALL):
        task_id = int(match.group(1))
        task_desc = match.group(2).strip()
        expected_apis = match.group(3).strip() if match.group(3) else "unknown"

        tasks.append({
            'id': task_id,
            'description': task_desc,
            'expected_apis': expected_apis
        })

    return tasks


def run_expanded_tests(
    nov3_dir: str,
    output_dir: str,
    test_subset: List[int] = None,
    max_feedback_rounds: int = 3,
    group_filter: str = None
):
    """
    Run expanded framework tests on task variations.

    Args:
        nov3_dir: Path to nov3 directory
        output_dir: Directory to save results
        test_subset: Optional list of task IDs to test
        max_feedback_rounds: Max feedback iterations per task
        group_filter: Optional group name to filter (e.g., "Group 3")
    """
    print("="*70)
    print("EXPANDED FRAMEWORK TESTS - ALL PLANNING APIS")
    print("="*70)
    print("\nTesting: A*, RRT, RRT*, PRM, MILP TSP, Potential Fields")
    print("="*70)

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n✗ OPENAI_API_KEY environment variable not set")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    # Create environment
    print(f"\nLoading environment from: {nov3_dir}")
    env = create_nov3_planning_env(nov3_dir)
    print(f"✓ Environment loaded")

    # Load task variations
    tasks_file = Path(nov3_dir) / "tasks_nl_variations.md"
    if not tasks_file.exists():
        print(f"\n✗ Task variations file not found: {tasks_file}")
        print("Expected file: tasks_nl_variations.md")
        sys.exit(1)

    all_tasks = load_task_variations(str(tasks_file))
    print(f"✓ Loaded {len(all_tasks)} task variations")

    # Filter by group if specified
    if group_filter:
        print(f"\nFiltering tasks for: {group_filter}")
        # This would require parsing group markers from the file
        # For now, just note the filter

    # Filter subset if specified
    if test_subset:
        tasks_to_test = [t for t in all_tasks if t['id'] in test_subset]
        print(f"Testing subset: {test_subset} ({len(tasks_to_test)} tasks)")
    else:
        tasks_to_test = all_tasks
        print(f"Testing all {len(tasks_to_test)} tasks")

    # Create task parser
    from custom_semantic_mapper import CustomSemanticMapper
    from custom_scene_adapter import load_custom_scene
    scene_config = load_custom_scene(nov3_dir)
    semantic_mapper = CustomSemanticMapper(scene_config)
    task_parser = CustomNLTaskParser(semantic_mapper)

    # Create synthesizer
    synthesizer = LLMCodeSynthesizer(
        env=env,
        output_dir=output_dir,
        max_feedback_rounds=max_feedback_rounds
    )

    # Run tests
    results = []
    success_count = 0
    start_time = datetime.now()

    for task in tasks_to_test:
        task_id = task['id']
        task_desc = task['description']
        expected_apis = task['expected_apis']

        print(f"\n{'='*70}")
        print(f"TASK {task_id}")
        print(f"{'='*70}")
        print(f"Description: {task_desc[:80]}...")
        print(f"Expected APIs: {expected_apis}")

        # Parse waypoints from NL
        parsed_task = task_parser.parse_task(task_desc)
        waypoint_names = [wp.name for wp in parsed_task.waypoints]

        if len(waypoint_names) < 1:
            print(f"⚠ No waypoints extracted, skipping")
            continue

        print(f"Waypoints: {', '.join(waypoint_names)}")

        # Run synthesis
        result = synthesizer.synthesize_and_execute(
            task_id=task_id,
            task_description=task_desc,
            waypoint_names=waypoint_names,
            seed=42 + task_id
        )

        # Add expected APIs to result for comparison
        result.expected_apis = expected_apis

        results.append(result)

        if result.success:
            success_count += 1
            print(f"✓ SUCCESS: Path length {result.path_length:.1f}m")
        else:
            print(f"✗ FAILED")

        # Compare actual vs expected APIs
        if result.selected_apis:
            actual = set(result.selected_apis)
            print(f"Selected APIs: {', '.join(result.selected_apis)}")

        # Save intermediate results
        _save_results_json(results, output_dir)

    # Final summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"Total tasks: {len(results)}")
    print(f"✓ Successful: {success_count} ({success_count/len(results)*100:.1f}%)")
    print(f"✗ Failed: {len(results) - success_count} ({(len(results)-success_count)/len(results)*100:.1f}%)")
    print(f"Total time: {duration:.1f}s")
    print(f"Avg time/task: {duration/len(results):.1f}s")

    # API usage statistics
    print(f"\n{'─'*70}")
    print("API Usage Statistics:")
    print(f"{'─'*70}")

    api_counts = defaultdict(int)
    api_success = defaultdict(int)

    for result in results:
        for api in result.selected_apis:
            api_counts[api] += 1
            if result.success:
                api_success[api] += 1

    for api in sorted(api_counts.keys()):
        count = api_counts[api]
        success = api_success[api]
        success_rate = (success / count * 100) if count > 0 else 0
        print(f"  {api:15s}: {count:2d} tasks ({count/len(results)*100:5.1f}%), "
              f"{success:2d} succeeded ({success_rate:5.1f}%)")

    # API combination analysis
    print(f"\n{'─'*70}")
    print("API Combination Analysis:")
    print(f"{'─'*70}")

    combo_counts = defaultdict(int)
    for result in results:
        combo = tuple(sorted(result.selected_apis))
        combo_counts[combo] += 1

    for combo, count in sorted(combo_counts.items(), key=lambda x: -x[1]):
        combo_str = " + ".join(combo) if combo else "none"
        print(f"  {combo_str:40s}: {count:2d} tasks")

    # Expected vs Actual API comparison
    print(f"\n{'─'*70}")
    print("Expected vs Actual API Analysis:")
    print(f"{'─'*70}")

    matches = 0
    for result in results:
        if hasattr(result, 'expected_apis'):
            print(f"Task {result.task_id:02d}:")
            print(f"  Expected: {result.expected_apis}")
            print(f"  Actual:   {', '.join(result.selected_apis)}")

    # Save final results
    _save_results_json(results, output_dir)
    _generate_markdown_report(results, output_dir, duration)

    print(f"\n{'='*70}")
    print(f"✓ Results saved to: {output_dir}")
    print(f"  - results.json")
    print(f"  - EXPANDED_TEST_REPORT.md")
    print(f"  - synthesized_code/task_XX_*.py")
    print(f"{'='*70}")


def _save_results_json(results: List[SynthesisResult], output_dir: str):
    """Save results to JSON."""
    output_path = Path(output_dir) / "results.json"

    results_data = []
    for r in results:
        results_data.append({
            'task_id': r.task_id,
            'task_description': r.task_description,
            'waypoints': r.waypoint_names,
            'success': r.success,
            'num_rounds': r.num_rounds,
            'selected_apis': r.selected_apis,
            'expected_apis': getattr(r, 'expected_apis', 'unknown'),
            'path_length': float(r.path_length) if r.path_length else None,
            'execution_time': r.execution_time,
            'error_log': r.error_log
        })

    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)


def _generate_markdown_report(results: List[SynthesisResult], output_dir: str, duration: float):
    """Generate comprehensive markdown report."""
    report_path = Path(output_dir) / "EXPANDED_TEST_REPORT.md"

    success_count = sum(1 for r in results if r.success)

    # Count API usage
    from collections import defaultdict
    api_counts = defaultdict(int)
    api_success = defaultdict(int)

    for result in results:
        for api in result.selected_apis:
            api_counts[api] += 1
            if result.success:
                api_success[api] += 1

    with open(report_path, 'w') as f:
        f.write("# Expanded Framework Test Report\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")
        f.write(f"**Framework**: LLM Code Synthesis (Expanded)\\n")
        f.write(f"**Planning APIs**: A*, RRT, RRT*, PRM, MILP TSP, Potential Fields\\n")
        f.write(f"**Total Tasks**: {len(results)}\\n\\n")
        f.write("---\\n\\n")

        f.write("## Executive Summary\\n\\n")
        f.write(f"- ✅ **Successful**: {success_count} ({success_count/len(results)*100:.1f}%)\\n")
        f.write(f"- ✗ **Failed**: {len(results) - success_count} ({(len(results)-success_count)/len(results)*100:.1f}%)\\n")
        f.write(f"- ⏱ **Total Time**: {duration:.1f}s\\n")
        f.write(f"- ⏱ **Avg Time/Task**: {duration/len(results):.1f}s\\n\\n")
        f.write("---\\n\\n")

        f.write("## API Usage Statistics\\n\\n")
        f.write("| API | Tasks | Success | Success Rate |\\n")
        f.write("|-----|-------|---------|--------------|\\n")

        for api in sorted(api_counts.keys()):
            count = api_counts[api]
            success = api_success[api]
            success_rate = (success / count * 100) if count > 0 else 0
            f.write(f"| {api} | {count} | {success} | {success_rate:.1f}% |\\n")

        f.write("\\n---\\n\\n")

        f.write("## Task Results\\n\\n")
        f.write("| # | Description | Status | Expected APIs | Actual APIs | Path | Time |\\n")
        f.write("|---|-------------|--------|---------------|-------------|------|------|\\n")

        for r in results:
            status = "✅" if r.success else "✗"
            desc = r.task_description[:40] + "..." if len(r.task_description) > 40 else r.task_description
            expected = getattr(r, 'expected_apis', 'unknown')
            actual = ", ".join(r.selected_apis) if r.selected_apis else "N/A"
            path = f"{r.path_length:.1f}m" if r.path_length else "N/A"

            f.write(f"| {r.task_id:02d} | {desc} | {status} | {expected} | {actual} | {path} | {r.execution_time:.1f}s |\\n")

        f.write("\\n---\\n\\n")

        f.write("## Expected vs Actual Analysis\\n\\n")
        f.write("Analysis of whether GPT-4 selected the expected planning APIs.\\n\\n")

        matches = 0
        mismatches = []

        for r in results:
            if hasattr(r, 'expected_apis'):
                expected = r.expected_apis.lower()
                actual = set(api.lower() for api in r.selected_apis)

                # Simple matching (could be more sophisticated)
                match = any(api in expected for api in actual)

                if match:
                    matches += 1
                else:
                    mismatches.append({
                        'task_id': r.task_id,
                        'expected': r.expected_apis,
                        'actual': ', '.join(r.selected_apis)
                    })

        if len(results) > 0:
            f.write(f"**Match Rate**: {matches}/{len(results)} ({matches/len(results)*100:.1f}%)\\n\\n")

        if mismatches:
            f.write("### Mismatches\\n\\n")
            f.write("| Task | Expected | Actual |\\n")
            f.write("|------|----------|--------|\\n")
            for m in mismatches[:10]:  # Show first 10
                f.write(f"| {m['task_id']:02d} | {m['expected']} | {m['actual']} |\\n")

        f.write("\\n---\\n\\n")

        f.write("## Detailed Results\\n\\n")
        for r in results:
            f.write(f"### Task {r.task_id:02d}: {'SUCCESS' if r.success else 'FAILED'}\\n\\n")
            f.write(f"**Description**: {r.task_description}\\n\\n")
            f.write(f"**Waypoints**: {', '.join(r.waypoint_names)}\\n\\n")
            f.write(f"**Expected APIs**: {getattr(r, 'expected_apis', 'unknown')}\\n\\n")
            f.write(f"**Selected APIs**: {', '.join(r.selected_apis)}\\n\\n")
            f.write(f"**Rounds**: {r.num_rounds}\\n\\n")

            if r.success:
                f.write(f"**Path Length**: {r.path_length:.2f}m\\n\\n")
                f.write(f"**Execution Time**: {r.execution_time:.2f}s\\n\\n")
            else:
                f.write(f"**Errors**:\\n")
                for err in r.error_log[:3]:  # Show first 3 errors
                    f.write(f"- {err[:150]}\\n")
                f.write("\\n")

            f.write("---\\n\\n")

    print(f"✓ Report saved to: {report_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run expanded framework tests")
    parser.add_argument("--nov3-dir", default=str(Path(__file__).parent),
                       help="Path to nov3 directory")
    parser.add_argument("--output-dir", default=None,
                       help="Output directory (default: nov3_dir/expanded_test_results)")
    parser.add_argument("--tasks", type=int, nargs="+", default=None,
                       help="Specific task IDs to test (default: all)")
    parser.add_argument("--max-rounds", type=int, default=3,
                       help="Maximum feedback rounds (default: 3)")
    parser.add_argument("--group", type=str, default=None,
                       help="Test specific group (e.g., 'Group 3')")

    args = parser.parse_args()

    nov3_dir = args.nov3_dir
    output_dir = args.output_dir or str(Path(nov3_dir) / "expanded_test_results")

    run_expanded_tests(
        nov3_dir=nov3_dir,
        output_dir=output_dir,
        test_subset=args.tasks,
        max_feedback_rounds=args.max_rounds,
        group_filter=args.group
    )
