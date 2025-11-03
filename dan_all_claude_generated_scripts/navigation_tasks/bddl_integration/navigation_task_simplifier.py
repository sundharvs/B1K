#!/usr/bin/env python3
"""
Navigation Task Simplifier

Converts complex BDDL NL tasks into simpler navigation-only task descriptions.
Extracts just the navigation-relevant information and constraints.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

sys.path.insert(0, str(Path(__file__).parent))

from bddl_nl_task_parser import NavigationTask, Waypoint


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


class NavigationTaskSimplifier:
    """
    Simplifies BDDL NL tasks to navigation-only descriptions.

    Process:
    1. Extract navigation waypoints
    2. Identify constraints (temporal, spatial, ordering)
    3. Generate simplified NL description
    4. Compute complexity score
    """

    def __init__(self):
        self.temporal_keywords = [
            'before', 'after', 'then', 'next', 'first', 'last',
            'sequence', 'order', 'following', 'preceded'
        ]

        self.spatial_keywords = [
            'near', 'close', 'within', 'approach', 'distance',
            'beside', 'next to', 'adjacent', 'far from'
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

        # Identify start and goal
        start_location = waypoint_names[0] if waypoint_names else "unknown"
        goal_location = waypoint_names[-1] if len(waypoint_names) > 1 else start_location

        # Extract constraints
        constraints = self._extract_constraints(task)

        # Check constraint types
        has_temporal = any(c.constraint_type == 'temporal' for c in constraints)
        has_spatial = any(c.constraint_type == 'spatial' for c in constraints)
        has_ordering = any(c.constraint_type == 'ordering' for c in constraints)

        # Generate simplified NL description
        nav_description = self._generate_navigation_description(
            waypoint_names, start_location, goal_location, constraints
        )

        # Compute complexity score
        complexity = self._compute_complexity(len(waypoint_names), constraints)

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
            complexity_score=complexity
        )

    def _extract_constraints(self, task: NavigationTask) -> List[NavigationConstraint]:
        """Extract navigation constraints from task"""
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
        for keyword in self.temporal_keywords:
            if keyword in description_lower:
                constraints.append(NavigationConstraint(
                    constraint_type='temporal',
                    description=f'Temporal constraint detected: "{keyword}"',
                    waypoints_involved=[],
                    severity='hard'
                ))
                break

        # Check for spatial constraints
        for keyword in self.spatial_keywords:
            if keyword in description_lower:
                constraints.append(NavigationConstraint(
                    constraint_type='spatial',
                    description=f'Spatial constraint detected: "{keyword}"',
                    waypoints_involved=[],
                    severity='soft'
                ))
                break

        # Check waypoint-specific constraints
        for i, wp in enumerate(task.waypoints):
            # Check if waypoint has action (implies specific approach needed)
            if wp.action and wp.action != 'Navigate':
                constraints.append(NavigationConstraint(
                    constraint_type='spatial',
                    description=f'Action "{wp.action}" requires specific approach to {wp.name}',
                    waypoints_involved=[wp.name],
                    severity='hard'
                ))

        return constraints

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

    def _compute_complexity(
        self,
        num_waypoints: int,
        constraints: List[NavigationConstraint]
    ) -> float:
        """
        Compute task complexity score (0-1).

        Higher score = more complex = likely needs MILP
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

    def recommend_planner(self, simplified_task: SimplifiedNavigationTask) -> str:
        """
        Recommend planner based on task characteristics.

        Args:
            simplified_task: SimplifiedNavigationTask

        Returns:
            Recommended planner name: 'astar', 'rrt', or 'milp'
        """
        # Use MILP if:
        # 1. Multiple hard constraints
        # 2. Temporal constraints present
        # 3. Many waypoints (>3) with ordering
        # 4. High complexity score (>0.5)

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

        # Default to A* for everything else
        return 'astar'


def simplify_bddl_task(task: NavigationTask) -> SimplifiedNavigationTask:
    """
    Convenience function to simplify BDDL task.

    Args:
        task: NavigationTask from BDDL parser

    Returns:
        SimplifiedNavigationTask
    """
    simplifier = NavigationTaskSimplifier()
    return simplifier.simplify(task)


if __name__ == "__main__":
    import argparse
    from bddl_nl_task_parser import parse_bddl_nl_task

    parser = argparse.ArgumentParser(description="Simplify BDDL NL Task to Navigation-Only")
    parser.add_argument(
        "task_json",
        type=str,
        help="Path to BDDL NL task JSON"
    )

    args = parser.parse_args()

    print("="*70)
    print("NAVIGATION TASK SIMPLIFIER")
    print("="*70)

    # Parse original task
    print(f"\n1. Parsing BDDL task: {args.task_json}")
    task = parse_bddl_nl_task(args.task_json)

    print(f"   Original task: {task.task_name}")
    print(f"   Waypoints: {len(task.waypoints)}")

    # Simplify
    print(f"\n2. Simplifying to navigation-only task...")
    simplifier = NavigationTaskSimplifier()
    simplified = simplifier.simplify(task)

    # Display results
    print(f"\n{'='*70}")
    print("SIMPLIFIED NAVIGATION TASK")
    print(f"{'='*70}")

    print(f"\nTask ID: {simplified.task_id}")
    print(f"Task Name: {simplified.task_name}")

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
