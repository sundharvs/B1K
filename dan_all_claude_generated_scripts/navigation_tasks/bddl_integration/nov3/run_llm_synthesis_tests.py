"""
Run LLM Code Synthesis Tests on All 12 Tasks

Executes the complete LLM-driven planning framework:
1. Parse natural language tasks
2. Let GPT-4 choose planning APIs (MILP TSP, A*, RRT)
3. Generate Python glue code
4. Execute and validate with feedback loop
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict

from nov3_planning_env import create_nov3_planning_env
from llm_code_synthesizer import LLMCodeSynthesizer, SynthesisResult
from custom_nl_task_parser import CustomNLTaskParser


def load_tasks(tasks_file: str) -> List[Dict]:
    """Load tasks from tasks_nl.md."""
    with open(tasks_file, 'r') as f:
        content = f.read()

    tasks = []
    import re
    pattern = r'#Task (\d+)\s*\n(.+?)(?=#Task|\Z)'

    for match in re.finditer(pattern, content, re.DOTALL):
        task_id = int(match.group(1))
        task_text = match.group(2).strip()
        tasks.append({
            'id': task_id,
            'description': task_text
        })

    return tasks


def run_synthesis_tests(
    nov3_dir: str,
    output_dir: str,
    test_subset: List[int] = None,
    max_feedback_rounds: int = 3
):
    """
    Run LLM synthesis tests on tasks.

    Args:
        nov3_dir: Path to nov3 directory
        output_dir: Directory to save results
        test_subset: Optional list of task IDs to test (None = all)
        max_feedback_rounds: Max feedback iterations per task
    """
    print("="*70)
    print("LLM CODE SYNTHESIS - FULL TEST SUITE")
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

    # Load tasks
    tasks_file = Path(nov3_dir) / "tasks_nl.md"
    all_tasks = load_tasks(str(tasks_file))
    print(f"✓ Loaded {len(all_tasks)} tasks")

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

        # Parse waypoints from NL
        parsed_task = task_parser.parse_task(task_desc)
        waypoint_names = [wp.name for wp in parsed_task.waypoints]

        if len(waypoint_names) < 1:
            print(f"\n⚠ Task {task_id}: No waypoints extracted, skipping")
            continue

        # Run synthesis
        result = synthesizer.synthesize_and_execute(
            task_id=task_id,
            task_description=task_desc,
            waypoint_names=waypoint_names,
            seed=42 + task_id  # Different seed per task
        )

        results.append(result)

        if result.success:
            success_count += 1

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

    # Detailed breakdown
    print(f"\n{'─'*70}")
    print("Task-by-Task Results:")
    print(f"{'─'*70}")

    for result in results:
        status = "✓" if result.success else "✗"
        apis = ', '.join(result.selected_apis) if result.selected_apis else "none"
        rounds = f"{result.num_rounds}r" if result.num_rounds > 0 else "0r"

        path_info = f"{result.path_length:.1f}m" if result.path_length else "N/A"

        print(f"{status} Task {result.task_id:02d}: {apis:20s} {rounds:3s} {path_info:8s} {result.execution_time:5.1f}s")

    # API usage statistics
    print(f"\n{'─'*70}")
    print("API Usage Statistics:")
    print(f"{'─'*70}")

    api_counts = {}
    for result in results:
        for api in result.selected_apis:
            api_counts[api] = api_counts.get(api, 0) + 1

    for api, count in sorted(api_counts.items(), key=lambda x: -x[1]):
        print(f"  {api:15s}: {count:2d} tasks ({count/len(results)*100:5.1f}%)")

    # Save final results
    _save_results_json(results, output_dir)
    _generate_markdown_report(results, output_dir, duration)

    print(f"\n{'='*70}")
    print(f"✓ Results saved to: {output_dir}")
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
            'path_length': float(r.path_length) if r.path_length else None,
            'execution_time': r.execution_time,
            'error_log': r.error_log
        })

    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)


def _generate_markdown_report(results: List[SynthesisResult], output_dir: str, duration: float):
    """Generate markdown report."""
    report_path = Path(output_dir) / "SYNTHESIS_REPORT.md"

    success_count = sum(1 for r in results if r.success)

    with open(report_path, 'w') as f:
        f.write("# LLM Code Synthesis - Test Report\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Framework**: GPT-4 2-Stage Code Synthesis\n")
        f.write(f"**Total Tasks**: {len(results)}\n\n")
        f.write("---\n\n")

        f.write("## Executive Summary\n\n")
        f.write(f"- ✅ **Successful**: {success_count} ({success_count/len(results)*100:.1f}%)\n")
        f.write(f"- ✗ **Failed**: {len(results) - success_count} ({(len(results)-success_count)/len(results)*100:.1f}%)\n")
        f.write(f"- ⏱ **Total Time**: {duration:.1f}s\n")
        f.write(f"- ⏱ **Avg Time/Task**: {duration/len(results):.1f}s\n\n")
        f.write("---\n\n")

        f.write("## Task Results\n\n")
        f.write("| # | Description | Status | APIs | Rounds | Path | Time |\n")
        f.write("|---|-------------|--------|------|--------|------|------|\n")

        for r in results:
            status = "✅" if r.success else "✗"
            desc = r.task_description[:50] + "..." if len(r.task_description) > 50 else r.task_description
            apis = ", ".join(r.selected_apis) if r.selected_apis else "N/A"
            path = f"{r.path_length:.1f}m" if r.path_length else "N/A"

            f.write(f"| {r.task_id:02d} | {desc} | {status} | {apis} | {r.num_rounds} | {path} | {r.execution_time:.1f}s |\n")

        f.write("\n---\n\n")

        f.write("## API Usage\n\n")
        api_counts = {}
        for r in results:
            for api in r.selected_apis:
                api_counts[api] = api_counts.get(api, 0) + 1

        for api, count in sorted(api_counts.items(), key=lambda x: -x[1]):
            f.write(f"- **{api}**: {count} tasks ({count/len(results)*100:.1f}%)\n")

        f.write("\n---\n\n")

        f.write("## Detailed Results\n\n")
        for r in results:
            f.write(f"### Task {r.task_id:02d}: {'SUCCESS' if r.success else 'FAILED'}\n\n")
            f.write(f"**Description**: {r.task_description}\n\n")
            f.write(f"**Waypoints**: {', '.join(r.waypoint_names)}\n\n")
            f.write(f"**Selected APIs**: {', '.join(r.selected_apis)}\n\n")
            f.write(f"**Rounds**: {r.num_rounds}\n\n")

            if r.success:
                f.write(f"**Path Length**: {r.path_length:.2f}m\n\n")
                f.write(f"**Execution Time**: {r.execution_time:.2f}s\n\n")
            else:
                f.write(f"**Errors**:\n")
                for err in r.error_log:
                    f.write(f"- {err[:200]}\n")
                f.write("\n")

            f.write("---\n\n")

    print(f"✓ Report saved to: {report_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LLM synthesis tests")
    parser.add_argument("--nov3-dir", default=str(Path(__file__).parent),
                       help="Path to nov3 directory")
    parser.add_argument("--output-dir", default=None,
                       help="Output directory (default: nov3_dir/synthesized_code)")
    parser.add_argument("--tasks", type=int, nargs="+", default=None,
                       help="Specific task IDs to test (default: all)")
    parser.add_argument("--max-rounds", type=int, default=3,
                       help="Maximum feedback rounds (default: 3)")

    args = parser.parse_args()

    nov3_dir = args.nov3_dir
    output_dir = args.output_dir or str(Path(nov3_dir) / "synthesized_code")

    run_synthesis_tests(
        nov3_dir=nov3_dir,
        output_dir=output_dir,
        test_subset=args.tasks,
        max_feedback_rounds=args.max_rounds
    )
