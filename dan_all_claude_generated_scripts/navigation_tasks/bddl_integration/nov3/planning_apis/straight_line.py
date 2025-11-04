"""
Straight-line planner (baseline).

Simplest possible planner - just returns start and goal.
Useful as a baseline for testing.
"""

import numpy as np


def solve_sequence(env, start=None, goal=None):
    """
    Straight-line planner.

    Args:
        env: PlanningEnv instance with start_pos and goal_pos (or pass as parameters)
        start: Optional (x, y) start position (overrides env.start_pos)
        goal: Optional (x, y) goal position (overrides env.goal_pos)

    Returns:
        path: (2, 2) numpy array with start and goal positions
    """
    # Handle start/goal parameters
    if start is not None:
        env.start_pos = np.array(start, dtype=float)
    if goal is not None:
        env.goal_pos = np.array(goal, dtype=float)

    path = np.array([
        env.start_pos,
        env.goal_pos
    ])

    return path


if __name__ == "__main__":
    print("Straight-line planner")
    print("Returns: np.array([start_pos, goal_pos])")
