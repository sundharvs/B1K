"""
Straight-line planner (baseline).

Simplest possible planner - just returns start and goal.
Useful as a baseline for testing.
"""

import numpy as np


def solve_sequence(env):
    """
    Straight-line planner.

    Args:
        env: B1KPlanningEnv instance with start_pos and goal_pos

    Returns:
        path: (2, 2) numpy array with start and goal positions
    """
    path = np.array([
        env.start_pos,
        env.goal_pos
    ])

    return path


if __name__ == "__main__":
    print("Straight-line planner")
    print("Returns: np.array([start_pos, goal_pos])")
