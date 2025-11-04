#!/usr/bin/env python3
"""
LLM-Based Constraint Analyzer

Uses OpenAI's GPT API to robustly detect navigation constraints in BDDL tasks.
Much more flexible than keyword matching.
"""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import openai


@dataclass
class LLMConstraintAnalysis:
    """Result from LLM constraint analysis"""
    has_temporal_constraints: bool
    has_spatial_constraints: bool
    has_ordering_constraints: bool
    temporal_explanation: str
    spatial_explanation: str
    ordering_explanation: str
    complexity_score: float  # 0-1
    reasoning: str
    raw_response: Dict[str, Any]


class LLMConstraintAnalyzer:
    """
    Analyzes navigation task constraints using LLM.

    More robust than keyword matching - understands semantic meaning.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Initialize LLM analyzer.

        Args:
            api_key: OpenAI API key (default: from OPENAI_API_KEY env var)
            model: Model to use (default: gpt-4o-mini for cost efficiency)
        """
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY')
        self.model = model

        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        # Set API key
        openai.api_key = self.api_key

    def analyze_constraints(
        self,
        task_description: str,
        waypoint_names: List[str],
        waypoint_actions: List[str]
    ) -> LLMConstraintAnalysis:
        """
        Analyze navigation task constraints using LLM.

        Args:
            task_description: Natural language task description
            waypoint_names: List of waypoint names
            waypoint_actions: List of actions at each waypoint

        Returns:
            LLMConstraintAnalysis
        """
        # Create structured prompt
        prompt = self._create_analysis_prompt(
            task_description,
            waypoint_names,
            waypoint_actions
        )

        # Call OpenAI API with JSON mode
        try:
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.1,  # Low temperature for consistency
                max_tokens=1000
            )

            # Parse response
            response_text = response.choices[0].message.content
            analysis_dict = json.loads(response_text)

            # Create result
            return LLMConstraintAnalysis(
                has_temporal_constraints=analysis_dict.get('has_temporal_constraints', False),
                has_spatial_constraints=analysis_dict.get('has_spatial_constraints', False),
                has_ordering_constraints=analysis_dict.get('has_ordering_constraints', False),
                temporal_explanation=analysis_dict.get('temporal_explanation', ''),
                spatial_explanation=analysis_dict.get('spatial_explanation', ''),
                ordering_explanation=analysis_dict.get('ordering_explanation', ''),
                complexity_score=float(analysis_dict.get('complexity_score', 0.5)),
                reasoning=analysis_dict.get('reasoning', ''),
                raw_response=analysis_dict
            )

        except Exception as e:
            # If LLM call fails, return conservative defaults
            return LLMConstraintAnalysis(
                has_temporal_constraints=False,
                has_spatial_constraints=False,
                has_ordering_constraints=False,
                temporal_explanation=f"LLM analysis failed: {str(e)}",
                spatial_explanation="",
                ordering_explanation="",
                complexity_score=0.5,
                reasoning=f"Error during LLM analysis: {str(e)}",
                raw_response={}
            )

    def _get_system_prompt(self) -> str:
        """Get system prompt for constraint analysis"""
        return """You are an expert at analyzing robotic navigation tasks and identifying constraints.

Your task is to analyze a navigation task description and identify three types of constraints:

1. **Temporal Constraints**: Requirements about the ORDER or TIMING of actions
   - Examples: "first go to X then Y", "after visiting A, go to B", "before doing X", "sequence", "in order"
   - Look for: ordering words, temporal relationships, dependencies between actions

2. **Spatial Constraints**: Requirements about POSITIONS, DISTANCES, or LOCATIONS
   - Examples: "approach within 1m", "stay near X", "avoid area Y", "at distance Z"
   - Look for: distance requirements, proximity constraints, specific positioning needs

3. **Ordering Constraints**: Strict requirements that waypoints MUST be visited in a specific sequence
   - Examples: "visit waypoints in order", "follow the sequence", "go through A, B, C in that order"
   - Look for: explicit ordering requirements (stricter than just temporal relationships)

Also assess the overall complexity of the navigation task (0.0 = trivial, 1.0 = very complex) based on:
- Number of waypoints
- Number and severity of constraints
- Difficulty of coordination required

Respond in JSON format with this exact structure:
{
    "has_temporal_constraints": true/false,
    "temporal_explanation": "explanation of why or why not",
    "has_spatial_constraints": true/false,
    "spatial_explanation": "explanation of why or why not",
    "has_ordering_constraints": true/false,
    "ordering_explanation": "explanation of why or why not",
    "complexity_score": 0.0-1.0,
    "reasoning": "overall reasoning for complexity score"
}

Be conservative but accurate. Only mark constraints as present if clearly indicated."""

    def _create_analysis_prompt(
        self,
        task_description: str,
        waypoint_names: List[str],
        waypoint_actions: List[str]
    ) -> str:
        """Create user prompt for analysis"""
        prompt_parts = []

        prompt_parts.append("Analyze the following navigation task for constraints:\n")

        # Task description
        prompt_parts.append(f"**Task Description:**")
        prompt_parts.append(f"{task_description}\n")

        # Waypoints
        prompt_parts.append(f"**Waypoints ({len(waypoint_names)}):**")
        for i, (name, action) in enumerate(zip(waypoint_names, waypoint_actions), 1):
            prompt_parts.append(f"{i}. {name} (action: {action})")

        prompt_parts.append("\nAnalyze this task and identify all navigation constraints.")
        prompt_parts.append("Return your analysis in the specified JSON format.")

        return "\n".join(prompt_parts)

    def recommend_planner(self, analysis: LLMConstraintAnalysis, num_waypoints: int) -> str:
        """
        Recommend planner based on LLM constraint analysis.

        Args:
            analysis: LLMConstraintAnalysis result
            num_waypoints: Number of waypoints in task

        Returns:
            Recommended planner name
        """
        # Strong indicators for MILP
        if analysis.has_temporal_constraints:
            return 'milp'

        if analysis.has_ordering_constraints and num_waypoints > 3:
            return 'milp'

        if analysis.complexity_score > 0.6:
            return 'milp'

        # Simple tasks use A*
        if num_waypoints <= 2 and analysis.complexity_score < 0.3:
            return 'astar'

        # Moderate complexity
        if analysis.complexity_score < 0.4:
            return 'rrt'

        # Default to A*
        return 'astar'


# Test function
if __name__ == "__main__":
    import sys

    # Check API key
    if not os.environ.get('OPENAI_API_KEY'):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("\nSet it with:")
        print("  export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    print("="*70)
    print("LLM CONSTRAINT ANALYZER - TEST")
    print("="*70)

    # Test cases
    test_cases = [
        {
            "description": "Navigate to the kitchen, then grasp water from the refrigerator, and finally approach the coffee table.",
            "waypoints": ["kitchen", "refrigerator", "coffee_table"],
            "actions": ["navigate", "grasp_from", "approach"]
        },
        {
            "description": "First go to the bedroom, then visit the bathroom.",
            "waypoints": ["bedroom", "bathroom"],
            "actions": ["navigate", "navigate"]
        },
        {
            "description": "Go to the table and pick up the book.",
            "waypoints": ["table"],
            "actions": ["navigate"]
        },
        {
            "description": "Visit the kitchen, living room, and bedroom in that specific order. Approach within 0.5m of each location.",
            "waypoints": ["kitchen", "living_room", "bedroom"],
            "actions": ["navigate", "navigate", "navigate"]
        }
    ]

    analyzer = LLMConstraintAnalyzer()

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST CASE {i}")
        print(f"{'='*70}")
        print(f"\nDescription: {test['description']}")
        print(f"Waypoints: {test['waypoints']}")

        # Analyze
        analysis = analyzer.analyze_constraints(
            test['description'],
            test['waypoints'],
            test['actions']
        )

        # Display results
        print(f"\n--- ANALYSIS RESULTS ---")
        print(f"Temporal Constraints: {'YES' if analysis.has_temporal_constraints else 'NO'}")
        if analysis.temporal_explanation:
            print(f"  → {analysis.temporal_explanation}")

        print(f"\nSpatial Constraints: {'YES' if analysis.has_spatial_constraints else 'NO'}")
        if analysis.spatial_explanation:
            print(f"  → {analysis.spatial_explanation}")

        print(f"\nOrdering Constraints: {'YES' if analysis.has_ordering_constraints else 'NO'}")
        if analysis.ordering_explanation:
            print(f"  → {analysis.ordering_explanation}")

        print(f"\nComplexity Score: {analysis.complexity_score:.2f} / 1.00")
        print(f"Reasoning: {analysis.reasoning}")

        # Recommendation
        planner = analyzer.recommend_planner(analysis, len(test['waypoints']))
        print(f"\nRecommended Planner: {planner.upper()}")

    print(f"\n{'='*70}")
    print("All tests complete!")
    print(f"{'='*70}")
