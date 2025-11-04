#!/usr/bin/env python3
"""
Comprehensive Test Runner for Custom Nov3 Dataset

Tests the robust BDDL navigation framework with custom annotated floor plan.
Runs all 12 tasks and generates detailed execution traces.
"""

import sys
import json
import time
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
import re

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

# Import custom adapters
from custom_scene_adapter import load_custom_scene, CustomSceneConfig
from custom_semantic_mapper import CustomSemanticMapper, SemanticLocation

# Import framework components
from bddl_nl_task_parser import NavigationTask, Waypoint


@dataclass
class CustomTaskResult:
    """Result from testing a custom task"""
    task_id: int
    task_text: str
    task_name: str
    success: bool
    waypoints_extracted: List[str]
    waypoints_resolved: int
    positions: List[Tuple[float, float]]
    connectivity_check: Optional[str]
    error: Optional[str]
    error_type: Optional[str]
    timing: Dict[str, float]
    warnings: List[str]
    trace: List[str]


class CustomNLTaskParser:
    """
    Parser for custom natural language tasks.

    Extracts waypoints from natural language descriptions.
    """

    def __init__(self, semantic_mapper: CustomSemanticMapper):
        """
        Initialize task parser.

        Args:
            semantic_mapper: CustomSemanticMapper for object/room lookup
        """
        self.mapper = semantic_mapper

        # All known objects and rooms
        self.known_objects = set(obj.name.lower() for obj in semantic_mapper.scene_config.objects)
        self.known_rooms = set(semantic_mapper.room_index.keys())

    def parse_task(self, task_text: str) -> NavigationTask:
        """
        Parse natural language task description.

        Extracts mentions of objects and rooms and creates waypoint sequence.

        Args:
            task_text: Natural language task description

        Returns:
            NavigationTask with extracted waypoints
        """
        # Extract all possible object/room mentions
        waypoint_candidates = self._extract_waypoint_candidates(task_text)

        # Create waypoints
        waypoints = []
        for i, name in enumerate(waypoint_candidates):
            wp_type = 'room' if name in self.known_rooms else 'object'
            waypoints.append(Waypoint(
                type=wp_type,
                name=name,
                action='navigate'
            ))

        # Infer task name from first 50 chars
        task_name = task_text[:50].strip()
        if len(task_text) > 50:
            task_name += "..."

        return NavigationTask(
            task_name=task_name,
            description=task_text,
            steps=[task_text],  # Single step for simplicity
            waypoints=waypoints
        )

    def _extract_waypoint_candidates(self, text: str) -> List[str]:
        """
        Extract potential waypoint mentions from text.

        Looks for:
        - Exact object names (e.g., "refrigerator", "coffee_table")
        - Room names (e.g., "kitchen", "living room")
        - Common variants (e.g., "fridge" → "refrigerator")

        Args:
            text: Task description text

        Returns:
            List of waypoint names in order of appearance
        """
        text_lower = text.lower()
        found_waypoints = []
        seen_positions = set()  # Track (name, position) to avoid duplicates

        # Search for all known objects and rooms
        all_names = list(self.known_objects) + list(self.known_rooms)

        # Also add common synonyms
        synonyms = {
            'fridge': 'refrigerator',
            'washer': 'washing_machine',
            'living room': 'living_room',
            'laundry room': 'laundry_room',
        }

        # Find all matches with positions
        matches = []

        for name in all_names:
            # Try exact name
            search_name = name.replace('_', ' ')  # "coffee_table" → "coffee table"
            pos = text_lower.find(search_name)
            if pos != -1:
                matches.append((pos, name))

        # Find synonym matches
        for synonym, canonical in synonyms.items():
            pos = text_lower.find(synonym)
            if pos != -1:
                matches.append((pos, canonical))

        # Sort by position (order of appearance)
        matches.sort(key=lambda x: x[0])

        # Extract unique waypoints in order
        for pos, name in matches:
            if (name, pos) not in seen_positions:
                found_waypoints.append(name)
                seen_positions.add((name, pos))

        return found_waypoints


class CustomFrameworkTester:
    """
    Comprehensive test runner for custom nov3 dataset.

    Integrates custom scene with robust framework components.
    """

    def __init__(self, nov3_dir: str):
        """
        Initialize tester.

        Args:
            nov3_dir: Path to nov3 directory
        """
        self.nov3_dir = Path(nov3_dir)
        self.output_dir = self.nov3_dir / "execution_traces"
        self.output_dir.mkdir(exist_ok=True)

        # Load custom scene
        print("Loading custom scene...")
        self.scene_config = load_custom_scene(str(self.nov3_dir))

        # Create semantic mapper
        print("Creating semantic mapper...")
        self.semantic_mapper = CustomSemanticMapper(self.scene_config)

        # Create task parser
        print("Creating task parser...")
        self.task_parser = CustomNLTaskParser(self.semantic_mapper)

        # Results
        self.results = []

    def load_tasks(self) -> List[Tuple[int, str]]:
        """
        Load tasks from tasks_nl.md.

        Returns:
            List of (task_id, task_text) tuples
        """
        tasks_file = self.nov3_dir / "tasks_nl.md"

        with open(tasks_file, 'r') as f:
            content = f.read()

        # Parse tasks
        tasks = []
        pattern = r'#Task (\d+)\s*\n(.+?)(?=#Task|\Z)'

        for match in re.finditer(pattern, content, re.DOTALL):
            task_id = int(match.group(1))
            task_text = match.group(2).strip()
            tasks.append((task_id, task_text))

        return tasks

    def run_task(self, task_id: int, task_text: str) -> CustomTaskResult:
        """
        Run a single task through the framework.

        Args:
            task_id: Task ID
            task_text: Natural language task description

        Returns:
            CustomTaskResult with execution details
        """
        print(f"\n{'='*70}")
        print(f"TASK {task_id:02d}")
        print(f"{'='*70}")
        print(f"Description: {task_text[:100]}...")

        result = CustomTaskResult(
            task_id=task_id,
            task_text=task_text,
            task_name=task_text[:50],
            success=False,
            waypoints_extracted=[],
            waypoints_resolved=0,
            positions=[],
            connectivity_check=None,
            error=None,
            error_type=None,
            timing={},
            warnings=[],
            trace=[]
        )

        start_time = time.time()

        try:
            # Stage 1: Parse task
            print("\nStage 1: Parsing natural language task...")
            parse_start = time.time()

            task = self.task_parser.parse_task(task_text)
            result.waypoints_extracted = [wp.name for wp in task.waypoints]

            parse_time = time.time() - parse_start
            result.timing['parse'] = parse_time
            result.trace.append(f"✓ Parsed task: {len(task.waypoints)} waypoints extracted")

            print(f"  ✓ Extracted waypoints: {result.waypoints_extracted}")
            print(f"  ✓ Parse time: {parse_time:.3f}s")

            # Stage 2: Resolve waypoints
            print("\nStage 2: Resolving waypoints to positions...")
            resolve_start = time.time()

            positions, warnings = self._resolve_waypoints(task.waypoints)
            result.positions = positions
            result.waypoints_resolved = len(positions)
            result.warnings = warnings

            resolve_time = time.time() - resolve_start
            result.timing['resolve'] = resolve_time
            result.trace.append(f"✓ Resolved {len(positions)}/{len(task.waypoints)} waypoints")

            print(f"  ✓ Resolved {len(positions)}/{len(task.waypoints)} waypoints")
            if warnings:
                print(f"  ⚠ Warnings: {len(warnings)}")
                for w in warnings[:3]:
                    print(f"    - {w}")

            # Stage 3: Validate waypoints
            if len(positions) < 2:
                raise ValueError(
                    f"Need at least 2 waypoints for navigation, got {len(positions)}. "
                    f"Original task had {len(task.waypoints)} waypoints."
                )

            # Check for degenerate solution
            start_pos = positions[0]
            goal_pos = positions[-1]
            distance = ((goal_pos[0] - start_pos[0])**2 + (goal_pos[1] - start_pos[1])**2)**0.5

            if distance < 0.5:
                raise ValueError(
                    f"DEGENERATE TASK: Start and goal are too close "
                    f"(distance: {distance:.2f}m). This creates a trivial task."
                )

            # Stage 4: Connectivity check
            print("\nStage 3: Checking waypoint connectivity...")
            conn_start = time.time()

            is_connected, conn_msg = self._check_connectivity(positions)
            result.connectivity_check = "PASSED" if is_connected else "FAILED"

            conn_time = time.time() - conn_start
            result.timing['connectivity'] = conn_time

            if not is_connected:
                raise ValueError(f"Connectivity check failed: {conn_msg}")

            result.trace.append(f"✓ Connectivity check passed")
            print(f"  ✓ {conn_msg} ({conn_time:.3f}s)")

            # Success!
            total_time = time.time() - start_time
            result.success = True
            result.timing['total'] = total_time
            result.trace.append(f"✓ Task validation completed in {total_time:.3f}s")

            print(f"\n{'='*70}")
            print(f"✓ TASK {task_id:02d} PASSED")
            print(f"{'='*70}")
            print(f"Waypoints: {len(positions)}/{len(task.waypoints)}")
            print(f"Start → Goal distance: {distance:.2f}m")
            print(f"Total time: {total_time:.3f}s")

        except ValueError as e:
            error_time = time.time() - start_time
            result.timing['total'] = error_time
            result.error = str(e)
            result.error_type = 'VALIDATION_ERROR'
            result.trace.append(f"✗ Validation error: {str(e)[:100]}")

            print(f"\n{'='*70}")
            print(f"✗ TASK {task_id:02d} FAILED (Validation)")
            print(f"{'='*70}")
            print(f"Error: {str(e)[:200]}")
            print(f"Time: {error_time:.3f}s")

        except Exception as e:
            error_time = time.time() - start_time
            result.timing['total'] = error_time
            result.error = str(e)
            result.error_type = 'UNEXPECTED_ERROR'
            result.trace.append(f"✗ Unexpected error: {str(e)[:100]}")

            print(f"\n{'='*70}")
            print(f"✗ TASK {task_id:02d} FAILED (Unexpected)")
            print(f"{'='*70}")
            print(f"Error: {str(e)}")
            print(f"Traceback:\n{traceback.format_exc()[:500]}")

        return result

    def _resolve_waypoints(self, waypoints: List[Waypoint]) -> Tuple[List[Tuple[float, float]], List[str]]:
        """
        Resolve waypoints to world coordinates.

        Args:
            waypoints: List of Waypoint objects

        Returns:
            (positions, warnings) tuple
        """
        positions = []
        warnings = []

        for wp in waypoints:
            loc = self.semantic_mapper.get_location(wp.name)

            if loc is None:
                warnings.append(f"Could not resolve '{wp.name}'")
                continue

            positions.append((loc.position_2d[0], loc.position_2d[1]))

        return positions, warnings

    def _check_connectivity(self, positions: List[Tuple[float, float]]) -> Tuple[bool, str]:
        """
        Check if all waypoint positions are connected.

        Uses A* pathfinding (more reliable than BFS with iteration limits).

        Args:
            positions: List of (x, y) positions

        Returns:
            (is_connected, message)
        """
        from astar_pathfinding import AStarPathfinder

        pathfinder = AStarPathfinder(self.scene_config.binary_map, self.scene_config.map_resolution)
        is_connected, message, paths = pathfinder.check_connectivity(positions)

        return is_connected, message

    def generate_trace(self, result: CustomTaskResult):
        """Generate markdown trace for a task."""
        task_dir = self.output_dir / f"task_{result.task_id:02d}"
        task_dir.mkdir(exist_ok=True)

        trace_file = task_dir / "EXECUTION_TRACE.md"

        with open(trace_file, 'w') as f:
            f.write(f"# Task {result.task_id:02d}: Custom Navigation Task\n\n")
            f.write(f"**Framework Version**: 2.0 (Robust + Custom Scene)\n")
            f.write(f"**Execution Date**: {datetime.now().isoformat()}\n")
            f.write(f"**Status**: {'✅ SUCCESS' if result.success else '✗ FAILED'}\n")
            f.write(f"**Total Time**: {result.timing.get('total', 0):.3f}s\n\n")
            f.write("---\n\n")

            f.write("## 1. Task Description\n\n")
            f.write(f"```\n{result.task_text}\n```\n\n")

            f.write("## 2. Execution Stages\n\n")

            f.write("### Stage 1: Natural Language Parsing\n")
            f.write(f"- Time: {result.timing.get('parse', 0):.3f}s\n")
            f.write(f"- Waypoints extracted: {len(result.waypoints_extracted)}\n")
            f.write(f"- Extracted: {', '.join(result.waypoints_extracted)}\n\n")

            f.write("### Stage 2: Waypoint Resolution\n")
            f.write(f"- Time: {result.timing.get('resolve', 0):.3f}s\n")
            f.write(f"- Resolved: {result.waypoints_resolved}/{len(result.waypoints_extracted)}\n")

            if result.warnings:
                f.write(f"- Warnings: {len(result.warnings)}\n")
                for w in result.warnings:
                    f.write(f"  - {w}\n")
            f.write("\n")

            if result.positions:
                f.write("**Resolved Positions**:\n")
                for i, pos in enumerate(result.positions):
                    f.write(f"{i+1}. ({pos[0]:.2f}, {pos[1]:.2f})m\n")
                f.write("\n")

            if 'connectivity' in result.timing:
                f.write("### Stage 3: Connectivity Check\n")
                f.write(f"- Time: {result.timing.get('connectivity', 0):.3f}s\n")
                f.write(f"- Status: {result.connectivity_check}\n\n")

            f.write("## 3. Results\n\n")

            if result.success:
                f.write("✅ **Task validation passed**\n\n")
                f.write("The robust framework successfully:\n")
                f.write("- Extracted waypoints from natural language\n")
                f.write("- Resolved waypoints to world coordinates\n")
                f.write("- Validated no degenerate solutions\n")
                f.write("- Verified waypoint connectivity\n\n")
            else:
                f.write(f"✗ **Task failed**: {result.error_type}\n\n")
                f.write(f"**Error Message**:\n```\n{result.error}\n```\n\n")

            f.write("## 4. Execution Trace\n\n")
            for trace_line in result.trace:
                f.write(f"- {trace_line}\n")
            f.write("\n")

            f.write("## 5. Timing Breakdown\n\n")
            f.write("| Stage | Time (s) | Percentage |\n")
            f.write("|-------|----------|------------|\n")
            total = result.timing.get('total', 0.001)
            for stage, time_val in result.timing.items():
                if stage != 'total':
                    pct = (time_val / total) * 100
                    f.write(f"| {stage.capitalize()} | {time_val:.3f} | {pct:.1f}% |\n")
            f.write(f"| **Total** | **{total:.3f}** | **100.0%** |\n\n")

            f.write("---\n\n")
            f.write("*Trace generated by Custom Framework Test Runner*\n")

        print(f"  📄 Trace saved: {trace_file}")

    def generate_summary(self):
        """Generate master summary of all results."""
        summary_file = self.output_dir / "MASTER_SUMMARY.md"

        successful = [r for r in self.results if r.success]
        validation_errors = [r for r in self.results if r.error_type == 'VALIDATION_ERROR']
        unexpected_errors = [r for r in self.results if r.error_type == 'UNEXPECTED_ERROR']

        with open(summary_file, 'w') as f:
            f.write("# Custom Nov3 Dataset - Test Results\n\n")
            f.write(f"**Execution Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Framework Version**: 2.0 (Robust + Custom Scene)\n")
            f.write(f"**Scene**: Custom Annotated Floor Plan\n")
            f.write(f"**Total Tasks**: {len(self.results)}\n\n")
            f.write("---\n\n")

            f.write("## Executive Summary\n\n")
            f.write(f"- ✅ **Successful**: {len(successful)} ({len(successful)/len(self.results)*100:.0f}%)\n")
            f.write(f"- ⚠ **Validation Errors**: {len(validation_errors)} ({len(validation_errors)/len(self.results)*100:.0f}%)\n")
            f.write(f"- ✗ **Unexpected Errors**: {len(unexpected_errors)} ({len(unexpected_errors)/len(self.results)*100:.0f}%)\n\n")

            f.write("---\n\n")

            f.write("## Task Results\n\n")
            f.write("| # | Task Description | Status | Waypoints | Time |\n")
            f.write("|---|------------------|--------|-----------|------|\n")

            for r in self.results:
                status = "✅" if r.success else "✗"
                desc = r.task_text[:40] + "..." if len(r.task_text) > 40 else r.task_text
                time_val = r.timing.get('total', 0)
                waypoints = f"{r.waypoints_resolved}/{len(r.waypoints_extracted)}"

                f.write(f"| {r.task_id:02d} | {desc} | {status} | {waypoints} | {time_val:.2f}s |\n")

            f.write("\n---\n\n")
            f.write("*Summary generated by Custom Framework Test Runner*\n")

        print(f"\n📊 Master summary saved: {summary_file}")

    def run_all(self):
        """Run all tasks."""
        print(f"\n{'='*70}")
        print("CUSTOM DATASET TEST - 12 TASKS")
        print(f"{'='*70}\n")
        print(f"Scene: Custom Nov3 Annotated Floor Plan")
        print(f"Output: {self.output_dir}\n")

        # Load tasks
        tasks = self.load_tasks()
        print(f"Loaded {len(tasks)} tasks\n")

        # Run each task
        for task_id, task_text in tasks:
            result = self.run_task(task_id, task_text)
            self.results.append(result)
            self.generate_trace(result)
            time.sleep(0.1)

        # Generate summary
        print(f"\n{'='*70}")
        print("GENERATING MASTER SUMMARY")
        print(f"{'='*70}\n")
        self.generate_summary()

        # Final statistics
        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}\n")

        successful = len([r for r in self.results if r.success])
        validation = len([r for r in self.results if r.error_type == 'VALIDATION_ERROR'])
        unexpected = len([r for r in self.results if r.error_type == 'UNEXPECTED_ERROR'])

        print(f"Total tasks: {len(self.results)}")
        print(f"✅ Successful: {successful} ({successful/len(self.results)*100:.0f}%)")
        print(f"⚠ Validation errors: {validation} ({validation/len(self.results)*100:.0f}%)")
        print(f"✗ Unexpected errors: {unexpected} ({unexpected/len(self.results)*100:.0f}%)")
        print(f"\nOutput directory: {self.output_dir}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    nov3_dir = Path(__file__).parent

    tester = CustomFrameworkTester(str(nov3_dir))
    tester.run_all()
