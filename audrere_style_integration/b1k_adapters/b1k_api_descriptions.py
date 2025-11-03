"""
B1K Planning API Descriptions

Provides descriptions of available planning algorithms for LLM prompts.
Similar to AUDR's z_descriptions.py but adapted for B1K.
"""

# API descriptions for LLM prompts
api_descriptions = {
    "astar": """A* grid-based path planner.
Input: start position (x, y), goal position (x, y), binary occupancy map, map resolution.
Output: (N, 2) numpy array of waypoints from start to goal.
Best for: Short to medium range navigation with static obstacles.
Computational complexity: O(n log n) where n is number of cells.
Usage: from b1k_planning_apis.astar import solve_sequence as solve_sequence_astar""",

    "rrt": """RRT (Rapidly-exploring Random Tree) sampling-based planner.
Input: start position, goal position, obstacle list, bounds, configuration collision function.
Output: (N, 2) numpy array of waypoints from start to goal.
Best for: Complex obstacle environments, longer range planning.
Computational complexity: O(n) where n is number of samples.
Usage: from b1k_planning_apis.rrt import solve_sequence as solve_sequence_rrt""",

    "rrt_star": """RRT* (optimal RRT variant) sampling-based planner.
Input: start position, goal position, obstacle list, bounds, configuration collision function.
Output: (N, 2) numpy array of optimized waypoints from start to goal.
Best for: When path quality matters more than planning speed.
Computational complexity: O(n log n) where n is number of samples.
Usage: from b1k_planning_apis.rrt_star import solve_sequence as solve_sequence_rrt_star""",

    "prm": """PRM (Probabilistic Roadmap) sampling-based planner.
Input: start position, goal position, obstacle list, bounds, number of nodes.
Output: (N, 2) numpy array of waypoints from start to goal.
Best for: Multi-query planning (preprocessing amortized over many queries).
Computational complexity: O(n^2) preprocessing, O(n log n) per query.
Usage: from b1k_planning_apis.prm import solve_sequence as solve_sequence_prm""",

    "straight_line": """Simple straight-line planner (baseline).
Input: start position, goal position.
Output: (2, 2) numpy array with just start and goal.
Best for: Simple cases with no obstacles or as a baseline.
Computational complexity: O(1).
Usage: from b1k_planning_apis.straight_line import solve_sequence as solve_sequence_straight_line""",
}


def get_api_description(api_name: str) -> str:
    """
    Get description for a specific API.

    Args:
        api_name: Name of the API (e.g., "astar", "rrt")

    Returns:
        Description string
    """
    return api_descriptions.get(api_name.lower(), f"API '{api_name}' not found")


def get_all_api_names() -> list:
    """Get list of all available API names."""
    return list(api_descriptions.keys())


def format_api_list_for_prompt() -> str:
    """
    Format API list for LLM prompt.

    Returns:
        Formatted string describing all available APIs
    """
    prompt = "You can use `from b1k_planning_apis.xxx import solve_sequence as solve_sequence_xxx` "
    prompt += f"where xxx is in {{{', '.join(get_all_api_names())}}}\n\n"

    for name, desc in api_descriptions.items():
        prompt += f"- {name.upper()}: {desc}\n\n"

    return prompt


# Code snippets for each API (used in 2-stage prompting)
api_code_snippets = {
    "astar": """
def solve_sequence(start, goal, binary_map, map_resolution, map_bounds):
    '''
    A* pathfinding on 2D grid.

    Args:
        start: (x, y) start position in world coordinates
        goal: (x, y) goal position in world coordinates
        binary_map: (H, W) numpy array, 0=occupied, 255=free
        map_resolution: meters per pixel
        map_bounds: dict with x_min, x_max, y_min, y_max

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal
    '''
    # Implementation uses standard A* on grid
    # Heuristic: Euclidean distance
    # Returns waypoints in world coordinates
    pass
""",

    "rrt": """
class Node:
    def __init__(self, pos):
        self.pos = pos
        self.parent = None

def solve_sequence(start, goal, bounds, collision_fn, max_iterations=5000, step_size=0.5):
    '''
    RRT pathfinding.

    Args:
        start: (x, y) start position
        goal: (x, y) goal position
        bounds: dict with x_min, x_max, y_min, y_max
        collision_fn: function that takes (x, y) and returns True if collision
        max_iterations: maximum sampling iterations
        step_size: maximum step size for tree extension

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal
    '''
    # Implementation:
    # 1. Sample random points in bounds
    # 2. Extend tree toward samples
    # 3. Check for goal connection
    # 4. Return path from start to goal
    pass
""",
}


def get_api_code_snippet(api_name: str) -> str:
    """
    Get code snippet for a specific API.

    Args:
        api_name: Name of the API

    Returns:
        Code snippet string
    """
    return api_code_snippets.get(api_name.lower(), f"# Code for '{api_name}' not available")


if __name__ == "__main__":
    print("Available B1K Planning APIs:")
    print("=" * 60)
    print(format_api_list_for_prompt())

    print("\nExample: Getting A* description")
    print("=" * 60)
    print(get_api_description("astar"))

    print("\nExample: Getting RRT code snippet")
    print("=" * 60)
    print(get_api_code_snippet("rrt"))
