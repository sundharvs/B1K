#!/usr/bin/env python3
"""
Enhanced Navigation Task Simplifier with LLM Integration

Converts complex BDDL NL tasks into simpler navigation-only task descriptions.
Uses LLM for robust constraint detection with keyword-based fallback.

Key improvements over original:
- LLM-based constraint detection (more robust than keywords)
- Automatic fallback to keyword matching if LLM unavailable
- Better handling of varied natural language
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

sys.path.insert(0, str(Path(__file__).parent))

from bddl_nl_task_parser import NavigationTask, Waypoint

# Try to import LLM analyzer (optional dependency)
try:
    from llm_constraint_analyzer import LLMConstraintAnalyzer, LLMConstraintAnalysis
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False


@dataclass
class NavigationConstraint:
    """Represents a navigation constraint"""
    constraint_type: str  # 'temporal', 'spatial', 'ordering'
    description: str
    waypoints_involved: List[str]
    severity: str = 'hard'  # 'hard' or 'soft'


@dataclass
class SimplifiedNavigationTask:
    """Simplified navigation-only task"""
    task_id: str
    task_name: str
    original_description: str

    # Navigation elements
    waypoints: List[str]  # List of waypoint names in order
    start_location: str
    goal_location: str

    # Simplified NL description
    navigation_nl_description: str

    # Constraints
    has_temporal_constraints: bool
    has_spatial_constraints: bool
    has_ordering_constraints: bool
    constraints: List[NavigationConstraint]

    # Metadata
    num_waypoints: int
    complexity_score: float  # 0-1, higher = more complex
    analysis_method: str  # 'llm' or 'keyword'


class EnhancedNavigationTaskSimplifier:
    """
    Enhanced simplifier with LLM integration.

    Process:
    1. Extract navigation waypoints
    2. Identify constraints using LLM (if available) or keywords (fallback)
    3. Generate simplified NL description
    4. Compute complexity score
    """

    def __init__(self, use_llm: bool = True, api_key: Optional[str] = None):
        """
        Initialize enhanced simplifier.

        Args:
            use_llm: Whether to use LLM (default: True if available)
            api_key: Optional OpenAI API key (default: from env)
        """
        self.use_llm = use_llm and LLM_AVAILABLE

        # Try to initialize LLM analyzer
        self.llm_analyzer = None
        if self.use_llm:
            try:
                # Check for API key
                api_key = api_key or os.environ.get('OPENAI_API_KEY')
                if api_key:
                    self.llm_analyzer = LLMConstraintAnalyzer(api_key=api_key)
                else:
                    self.use_llm = False
            except Exception as e:
                print(f"Warning: Could not initialize LLM analyzer: {e}")
                self.use_llm = False

        # Keyword-based fallback
        self.temporal_keywords = [
            'before', 'after', 'then', 'next', 'first', 'last',
            'sequence', 'order', 'following', 'preceded', 'subsequently'
        ]

        self.spatial_keywords = [
            'near', 'close', 'within', 'approach', 'distance',
            'beside', 'next to', 'adjacent', 'far from', 'proximity'
        ]

    def simplify(self, task: NavigationTask) -> SimplifiedNavigationTask:
        """
        Simplify BDDL navigation task.

        Args:
            task: Parsed NavigationTask from BDDL

        Returns:
            SimplifiedNavigationTask
        """
        # Extract waypoints
        waypoint_names = [wp.name for wp in task.waypoints]
        waypoint_actions = [wp.action or 'navigate' for wp in task.waypoints]

        # Identify start and goal
        start_location = waypoint_names[0] if waypoint_names else "unknown"
        goal_location = waypoint_names[-1] if len(waypoint_names) > 1 else start_location

        # Extract constraints using LLM or keywords
        if self.use_llm and self.llm_analyzer:
            analysis_method = 'llm'
            constraints, has_temporal, has_spatial, has_ordering, complexity = \
                self._extract_constraints_llm(task, waypoint_names, waypoint_actions)
        else:
            analysis_method = 'keyword'
            constraints, has_temporal, has_spatial, has_ordering, complexity = \
                self._extract_constraints_keyword(task)

        # Generate simplified NL description
        nav_description = self._generate_navigation_description(
            waypoint_names, start_location, goal_location, constraints
        )

        # Create task ID from name
        task_id = task.task_name.lower().replace(' ', '_')

        return SimplifiedNavigationTask(
            task_id=task_id,
            task_name=task.task_name,
            original_description=task.description,
            waypoints=waypoint_names,
            start_location=start_location,
            goal_location=goal_location,
            navigation_nl_description=nav_description,
            has_temporal_constraints=has_temporal,
            has_spatial_constraints=has_spatial,
            has_ordering_constraints=has_ordering,
            constraints=constraints,
            num_waypoints=len(waypoint_names),
            complexity_score=complexity,
            analysis_method=analysis_method
        )

    def _extract_constraints_llm(
        self,
        task: NavigationTask,
        waypoint_names: List[str],
        waypoint_actions: List[str]
    ) -> tuple:
        """Extract constraints using LLM"""
        try:
            # Call LLM analyzer
            analysis = self.llm_analyzer.analyze_constraints(
                task.description,
                waypoint_names,
                waypoint_actions
            )

            # Convert to constraint objects
            constraints = []

            # Add temporal constraint if detected
            if analysis.has_temporal_constraints:
                constraints.append(NavigationConstraint(
                    constraint_type='temporal',
                    description=analysis.temporal_explanation,
                    waypoints_involved=waypoint_names,
                    severity='hard'
                ))

            # Add spatial constraint if detected
            if analysis.has_spatial_constraints:
                constraints.append(NavigationConstraint(
                    constraint_type='spatial',
                    description=analysis.spatial_explanation,
                    waypoints_involved=waypoint_names,
                    severity='hard'
                ))

            # Add ordering constraint if detected
            if analysis.has_ordering_constraints:
                constraints.append(NavigationConstraint(
                    constraint_type='ordering',
                    description=analysis.ordering_explanation,
                    waypoints_involved=waypoint_names,
                    severity='hard'
                ))

            # Add action-specific constraints
            for i, (wp, action) in enumerate(zip(task.waypoints, waypoint_actions)):
                if action and action.lower() not in ['navigate', 'navigation']:
                    constraints.append(NavigationConstraint(
                        constraint_type='spatial',
                        description=f'Action "{action}" requires specific approach to {wp.name}',
                        waypoints_involved=[wp.name],
                        severity='hard'
                    ))

            return (
                constraints,
                analysis.has_temporal_constraints,
                analysis.has_spatial_constraints,
                analysis.has_ordering_constraints,
                analysis.complexity_score
            )

        except Exception as e:
            print(f"Warning: LLM constraint extraction failed: {e}")
            print("Falling back to keyword-based extraction...")
            return self._extract_constraints_keyword(task)

    def _extract_constraints_keyword(self, task: NavigationTask) -> tuple:
        """Extract constraints using keyword matching (fallback)"""
        constraints = []

        # Check for ordering constraints
        if task.constraints.get('visit_order', False):
            constraints.append(NavigationConstraint(
                constraint_type='ordering',
                description='Waypoints must be visited in specified order',
                waypoints_involved=[wp.name for wp in task.waypoints],
                severity='hard'
            ))

        # Check for temporal constraints in description
        description_lower = task.description.lower()
        has_temporal = False
        for keyword in self.temporal_keywords:
            if keyword in description_lower:
                constraints.append(NavigationConstraint(
                    constraint_type='temporal',
                    description=f'Temporal constraint detected: "{keyword}"',
                    waypoints_involved=[],
                    severity='hard'
                ))
                has_temporal = True
                break

        # Check for spatial constraints
        has_spatial = False
        for keyword in self.spatial_keywords:
            if keyword in description_lower:
                constraints.append(NavigationConstraint(
                    constraint_type='spatial',
                    description=f'Spatial constraint detected: "{keyword}"',
                    waypoints_involved=[],
                    severity='soft'
                ))
                has_spatial = True
                break

        # Check waypoint-specific constraints
        for i, wp in enumerate(task.waypoints):
            if wp.action and wp.action.lower() not in ['navigate', 'navigation']:
                constraints.append(NavigationConstraint(
                    constraint_type='spatial',
                    description=f'Action "{wp.action}" requires specific approach to {wp.name}',
                    waypoints_involved=[wp.name],
                    severity='hard'
                ))
                has_spatial = True

        # Compute complexity using simple heuristic
        complexity = self._compute_complexity_heuristic(len(task.waypoints), constraints)

        has_ordering = any(c.constraint_type == 'ordering' for c in constraints)

        return (
            constraints,
            has_temporal,
            has_spatial,
            has_ordering,
            complexity
        )

    def _compute_complexity_heuristic(
        self,
        num_waypoints: int,
        constraints: List[NavigationConstraint]
    ) -> float:
        """
        Compute task complexity score using heuristics (fallback).

        Returns:
            Score 0-1, higher = more complex
        """
        score = 0.0

        # Waypoint count contribution (max 0.3)
        waypoint_score = min(num_waypoints / 10.0, 1.0) * 0.3
        score += waypoint_score

        # Constraint contribution (max 0.7)
        hard_constraints = sum(1 for c in constraints if c.severity == 'hard')
        soft_constraints = sum(1 for c in constraints if c.severity == 'soft')

        constraint_score = min((hard_constraints * 0.15 + soft_constraints * 0.05), 0.7)
        score += constraint_score

        return min(score, 1.0)

    def _generate_navigation_description(
        self,
        waypoints: List[str],
        start: str,
        goal: str,
        constraints: List[NavigationConstraint]
    ) -> str:
        """Generate simplified natural language description"""

        if len(waypoints) == 0:
            return "No navigation waypoints specified."

        if len(waypoints) == 1:
            return f"Navigate to {waypoints[0]}."

        if len(waypoints) == 2:
            return f"Navigate from {start} to {goal}."

        # Multi-waypoint task
        description = f"Navigate from {start} to {goal}"

        # Add intermediate waypoints
        if len(waypoints) > 2:
            intermediate = waypoints[1:-1]
            if len(intermediate) == 1:
                description += f", passing through {intermediate[0]}"
            else:
                waypoint_list = ", ".join(intermediate[:-1]) + f", and {intermediate[-1]}"
                description += f", passing through {waypoint_list}"

        description += "."

        # Add constraint information
        ordering_constraints = [c for c in constraints if c.constraint_type == 'ordering']
        if ordering_constraints:
            description += " Waypoints must be visited in order."

        spatial_constraints = [c for c in constraints if c.constraint_type == 'spatial' and c.severity == 'hard']
        if spatial_constraints:
            description += " Specific approach positions required for some waypoints."

        return description

    def recommend_planner(self, simplified_task: SimplifiedNavigationTask) -> str:
        """
        Recommend planner based on task characteristics.

        Args:
            simplified_task: SimplifiedNavigationTask

        Returns:
            Recommended planner name: 'astar', 'rrt', or 'milp'
        """
        hard_constraints = [c for c in simplified_task.constraints if c.severity == 'hard']

        # Strong indicators for MILP
        if simplified_task.has_temporal_constraints:
            return 'milp'

        if len(hard_constraints) >= 2:
            return 'milp'

        if simplified_task.num_waypoints > 3 and simplified_task.has_ordering_constraints:
            return 'milp'

        if simplified_task.complexity_score > 0.5:
            return 'milp'

        # Use A* for simple tasks
        if simplified_task.num_waypoints <= 2 and not simplified_task.constraints:
            return 'astar'

        # Use RRT for moderate complexity
        if simplified_task.complexity_score < 0.3:
            return 'rrt'

        # Default to A*
        return 'astar'


# Convenience function
def simplify_bddl_task(task: NavigationTask, use_llm: bool = True) -> SimplifiedNavigationTask:
    """
    Convenience function to simplify BDDL task.

    Args:
        task: NavigationTask from BDDL parser
        use_llm: Whether to use LLM (default: True if available)

    Returns:
        SimplifiedNavigationTask
    """
    simplifier = EnhancedNavigationTaskSimplifier(use_llm=use_llm)
    return simplifier.simplify(task)


if __name__ == "__main__":
    import argparse
    from bddl_nl_task_parser import parse_bddl_nl_task

    parser = argparse.ArgumentParser(description="Enhanced Navigation Task Simplifier with LLM")
    parser.add_argument(
        "task_json",
        type=str,
        help="Path to BDDL NL task JSON"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM, use keyword-based only"
    )

    args = parser.parse_args()

    print("="*70)
    print("ENHANCED NAVIGATION TASK SIMPLIFIER")
    print("="*70)

    # Check LLM availability
    if not args.no_llm:
        if LLM_AVAILABLE and os.environ.get('OPENAI_API_KEY'):
            print("\n✓ LLM constraint analysis ENABLED")
        else:
            if not LLM_AVAILABLE:
                print("\n⚠ LLM module not available, using keyword-based analysis")
            else:
                print("\n⚠ OPENAI_API_KEY not set, using keyword-based analysis")
                print("   Set with: export OPENAI_API_KEY='your-key'")
    else:
        print("\n⚠ LLM disabled by --no-llm flag, using keyword-based analysis")

    # Parse original task
    print(f"\n1. Parsing BDDL task: {args.task_json}")
    task = parse_bddl_nl_task(args.task_json)

    print(f"   Original task: {task.task_name}")
    print(f"   Waypoints: {len(task.waypoints)}")

    # Simplify
    print(f"\n2. Simplifying to navigation-only task...")
    simplifier = EnhancedNavigationTaskSimplifier(use_llm=not args.no_llm)
    simplified = simplifier.simplify(task)

    # Display results
    print(f"\n{'='*70}")
    print("SIMPLIFIED NAVIGATION TASK")
    print(f"{'='*70}")

    print(f"\nTask ID: {simplified.task_id}")
    print(f"Task Name: {simplified.task_name}")
    print(f"Analysis Method: {simplified.analysis_method.upper()}")

    print(f"\nNavigation Description:")
    print(f"  {simplified.navigation_nl_description}")

    print(f"\nWaypoints ({simplified.num_waypoints}):")
    for i, wp in enumerate(simplified.waypoints, 1):
        print(f"  {i}. {wp}")

    print(f"\nRoute:")
    print(f"  Start: {simplified.start_location}")
    print(f"  Goal: {simplified.goal_location}")

    print(f"\nConstraints:")
    print(f"  Temporal: {'Yes' if simplified.has_temporal_constraints else 'No'}")
    print(f"  Spatial: {'Yes' if simplified.has_spatial_constraints else 'No'}")
    print(f"  Ordering: {'Yes' if simplified.has_ordering_constraints else 'No'}")
    print(f"  Total: {len(simplified.constraints)}")

    if simplified.constraints:
        print(f"\nDetailed Constraints:")
        for i, constraint in enumerate(simplified.constraints, 1):
            print(f"  {i}. [{constraint.constraint_type.upper()}] {constraint.description}")
            if constraint.waypoints_involved:
                print(f"     Waypoints: {', '.join(constraint.waypoints_involved)}")
            print(f"     Severity: {constraint.severity}")

    print(f"\nComplexity Score: {simplified.complexity_score:.2f} / 1.00")

    # Recommend planner
    recommended = simplifier.recommend_planner(simplified)
    print(f"\nRecommended Planner: {recommended.upper()}")

    reasoning = []
    if simplified.has_temporal_constraints:
        reasoning.append("- Has temporal constraints (requires MILP)")
    if len([c for c in simplified.constraints if c.severity == 'hard']) >= 2:
        reasoning.append("- Multiple hard constraints (requires MILP)")
    if simplified.num_waypoints > 3 and simplified.has_ordering_constraints:
        reasoning.append("- Many ordered waypoints (MILP beneficial)")
    if simplified.complexity_score > 0.5:
        reasoning.append("- High complexity score (MILP beneficial)")
    if simplified.num_waypoints <= 2 and not simplified.constraints:
        reasoning.append("- Simple point-to-point (A* efficient)")

    if reasoning:
        print(f"\nReasoning:")
        for r in reasoning:
            print(f"  {r}")

    print(f"\n{'='*70}")
