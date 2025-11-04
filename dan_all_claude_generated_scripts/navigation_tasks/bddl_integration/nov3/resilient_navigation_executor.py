#!/usr/bin/env python3
"""
Resilient Navigation Executor with GPT-4 Fallback

Orchestrates navigation tasks with intelligent retry and replanning using GPT-4.
Never gives up - keeps generating alternative plans until success or max attempts.
"""

import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from custom_scene_adapter import load_custom_scene, CustomSceneConfig
from custom_semantic_mapper import CustomSemanticMapper
from astar_pathfinding import AStarPathfinder
from gpt4_planner import GPT4NavigationPlanner, NavigationPlan


@dataclass
class ExecutionAttempt:
    """Records a single execution attempt."""
    attempt_number: int
    plan: NavigationPlan
    success: bool
    failure_reason: Optional[str] = None
    execution_time: float = 0.0
    waypoints_resolved: int = 0
    paths_found: List = field(default_factory=list)


@dataclass
class TaskExecution:
    """Complete execution history for a task."""
    task_id: int
    task_description: str
    attempts: List[ExecutionAttempt] = field(default_factory=list)
    final_success: bool = False
    total_time: float = 0.0


class ResilientNavigationExecutor:
    """
    Resilient navigation executor with GPT-4 replanning.

    Key features:
    - Never gives up on first failure
    - Uses GPT-4 to generate alternative plans
    - Validates plans before expensive navigation
    - Tracks all attempts for analysis
    """

    def __init__(
        self,
        scene_config: CustomSceneConfig,
        semantic_mapper: CustomSemanticMapper,
        gpt4_planner: GPT4NavigationPlanner,
        max_attempts: int = 5
    ):
        """
        Initialize executor.

        Args:
            scene_config: Scene configuration
            semantic_mapper: Semantic location mapper
            gpt4_planner: GPT-4 planner
            max_attempts: Maximum replanning attempts
        """
        self.scene_config = scene_config
        self.semantic_mapper = semantic_mapper
        self.gpt4_planner = gpt4_planner
        self.max_attempts = max_attempts

        # Create pathfinder
        self.pathfinder = AStarPathfinder(
            scene_config.binary_map,
            scene_config.map_resolution
        )

        # Get available objects/rooms for GPT-4
        stats = semantic_mapper.get_statistics()
        self.available_objects = [
            obj.name for obj in scene_config.objects
            if obj.category != 'Rooms'
        ]
        self.available_rooms = stats['rooms']

    def execute_task(
        self,
        task_id: int,
        task_description: str,
        initial_waypoints: Optional[List[str]] = None
    ) -> TaskExecution:
        """
        Execute navigation task with resilient replanning.

        Args:
            task_id: Task ID
            task_description: Natural language task description
            initial_waypoints: Optional initial waypoints (if None, GPT-4 generates them)

        Returns:
            TaskExecution with complete history
        """
        print(f"\n{'='*70}")
        print(f"TASK {task_id}: RESILIENT EXECUTION")
        print(f"{'='*70}")
        print(f"Description: {task_description[:100]}...")

        execution = TaskExecution(
            task_id=task_id,
            task_description=task_description
        )

        start_time = time.time()

        # Attempt 1: Use initial waypoints or generate with GPT-4
        if initial_waypoints:
            plan = NavigationPlan(
                waypoints=initial_waypoints,
                reasoning="Provided by NL parser",
                strategy="direct",
                confidence=1.0
            )
        else:
            print("\nGenerating initial plan with GPT-4...")
            plan = self.gpt4_planner.generate_initial_plan(
                task_description,
                self.available_objects,
                self.available_rooms
            )
            print(f"  ✓ GPT-4 plan: {plan.waypoints}")

        # Try execution attempts
        for attempt_num in range(1, self.max_attempts + 1):
            print(f"\n{'─'*70}")
            print(f"ATTEMPT {attempt_num}/{self.max_attempts}")
            print(f"{'─'*70}")
            print(f"Waypoints: {plan.waypoints}")
            print(f"Strategy: {plan.strategy}")
            print(f"Reasoning: {plan.reasoning}")

            attempt = self._execute_single_attempt(
                attempt_num,
                plan
            )

            execution.attempts.append(attempt)

            if attempt.success:
                print(f"\n✓✓✓ TASK {task_id} SUCCEEDED on attempt {attempt_num}! ✓✓✓")
                execution.final_success = True
                execution.total_time = time.time() - start_time
                return execution

            # Failed - generate revised plan with GPT-4
            print(f"\n✗ Attempt {attempt_num} failed: {attempt.failure_reason}")

            if attempt_num < self.max_attempts:
                print(f"\nGenerating revised plan with GPT-4...")
                try:
                    plan = self.gpt4_planner.generate_revised_plan(
                        task_description,
                        failed_waypoints=plan.waypoints,
                        failure_reason=attempt.failure_reason,
                        available_objects=self.available_objects,
                        available_rooms=self.available_rooms,
                        previous_attempts=[att.plan for att in execution.attempts]
                    )
                    print(f"  ✓ Revised plan: {plan.waypoints}")
                    print(f"  ✓ New reasoning: {plan.reasoning}")
                except Exception as e:
                    print(f"  ✗ GPT-4 replanning failed: {e}")
                    break

        # All attempts exhausted
        print(f"\n✗✗✗ TASK {task_id} FAILED after {len(execution.attempts)} attempts ✗✗✗")
        execution.total_time = time.time() - start_time
        return execution

    def _execute_single_attempt(
        self,
        attempt_num: int,
        plan: NavigationPlan
    ) -> ExecutionAttempt:
        """
        Execute a single navigation attempt.

        Args:
            attempt_num: Attempt number
            plan: Navigation plan to execute

        Returns:
            ExecutionAttempt with results
        """
        start_time = time.time()

        attempt = ExecutionAttempt(
            attempt_number=attempt_num,
            plan=plan,
            success=False
        )

        try:
            # Stage 1: Validate waypoints
            if len(plan.waypoints) < 2:
                raise ValueError(f"Need at least 2 waypoints, got {len(plan.waypoints)}")

            # Stage 2: Resolve waypoints to positions
            print("\nStage 1: Resolving waypoints...")
            positions = []
            unresolved = []

            for wp_name in plan.waypoints:
                loc = self.semantic_mapper.get_location(wp_name)
                if loc is None:
                    unresolved.append(wp_name)
                else:
                    positions.append((loc.position_2d[0], loc.position_2d[1]))

            if unresolved:
                raise ValueError(f"Could not resolve waypoints: {unresolved}")

            print(f"  ✓ Resolved {len(positions)}/{len(plan.waypoints)} waypoints")
            attempt.waypoints_resolved = len(positions)

            # Stage 3: Validate positions
            start_pos = positions[0]
            goal_pos = positions[-1]
            distance = ((goal_pos[0] - start_pos[0])**2 + (goal_pos[1] - start_pos[1])**2)**0.5

            if distance < 0.5:
                raise ValueError(f"Degenerate task: start == goal (distance: {distance:.2f}m)")

            # Stage 4: Check connectivity with A*
            print("\nStage 2: Checking connectivity with A*...")
            is_connected, conn_msg, paths = self.pathfinder.check_connectivity(positions)

            attempt.paths_found = paths

            if not is_connected:
                raise ValueError(f"Connectivity check failed: {conn_msg}")

            print(f"  ✓ {conn_msg}")

            # Stage 5: Execute navigation (placeholder - would call actual navigation API here)
            print("\nStage 3: Executing navigation...")
            print(f"  → Would execute navigation through {len(positions)} waypoints")
            print(f"  → Total estimated distance: {distance:.2f}m")

            # SUCCESS!
            attempt.success = True
            attempt.execution_time = time.time() - start_time

            print(f"\n✓ Attempt succeeded in {attempt.execution_time:.2f}s")

        except Exception as e:
            attempt.failure_reason = str(e)
            attempt.execution_time = time.time() - start_time
            print(f"\n✗ Attempt failed: {e}")

        return attempt

    def generate_execution_report(self, execution: TaskExecution) -> str:
        """Generate markdown report for task execution."""
        report = [
            f"# Task {execution.task_id}: Execution Report",
            "",
            f"**Description**: {execution.task_description}",
            f"**Final Result**: {'✓ SUCCESS' if execution.final_success else '✗ FAILED'}",
            f"**Total Time**: {execution.total_time:.2f}s",
            f"**Attempts**: {len(execution.attempts)}/{self.max_attempts}",
            "",
            "---",
            "",
            "## Execution Attempts",
            ""
        ]

        for attempt in execution.attempts:
            report.extend([
                f"### Attempt {attempt.attempt_number}: {attempt.plan.strategy.upper()}",
                "",
                f"**Waypoints**: {', '.join(attempt.plan.waypoints)}",
                f"**Reasoning**: {attempt.plan.reasoning}",
                f"**Result**: {'✓ SUCCESS' if attempt.success else '✗ FAILED'}",
                f"**Time**: {attempt.execution_time:.2f}s",
                ""
            ])

            if not attempt.success:
                report.append(f"**Failure Reason**: {attempt.failure_reason}")
                report.append("")

            if attempt.paths_found:
                report.append(f"**Paths Found**: {len([p for p in attempt.paths_found if p is not None])}/{len(attempt.plan.waypoints)-1}")
                report.append("")

        return "\n".join(report)


if __name__ == "__main__":
    import os

    print("="*70)
    print("RESILIENT NAVIGATION EXECUTOR TEST")
    print("="*70)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠ OPENAI_API_KEY environment variable not set")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        exit(1)

    # Load scene
    nov3_dir = Path(__file__).parent
    print("\nLoading scene...")
    scene_config = load_custom_scene(str(nov3_dir))

    print("Creating semantic mapper...")
    semantic_mapper = CustomSemanticMapper(scene_config)

    print("Creating GPT-4 planner...")
    gpt4_planner = GPT4NavigationPlanner()

    print("Creating executor...")
    executor = ResilientNavigationExecutor(
        scene_config,
        semantic_mapper,
        gpt4_planner,
        max_attempts=3
    )

    # Test with Task 1
    task_desc = "Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room, then make sure the fridge is closed."

    # Try with initial waypoints
    initial_waypoints = ['refrigerator', 'kitchen', 'coffee_table', 'living_room']

    execution = executor.execute_task(
        task_id=1,
        task_description=task_desc,
        initial_waypoints=initial_waypoints
    )

    # Generate report
    print("\n" + "="*70)
    print("EXECUTION REPORT")
    print("="*70)
    print(executor.generate_execution_report(execution))
