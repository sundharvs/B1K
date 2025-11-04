"""
Planning API Descriptions for LLM Prompts

Describes available planning tools and when to use them.
"""

from typing import List, Dict

# API descriptions for LLM
api_descriptions = {
    "milp_tsp": """MILP-based TSP (Traveling Salesman Problem) solver for TASK SCHEDULING.
Purpose: Find OPTIMAL VISIT ORDER for waypoints (not path planning!).
Input: List of waypoint positions [(x1,y1), (x2,y2), ...], start_idx
Output: List of waypoint indices in optimal visit order [0, 3, 1, 2, ...]
Best for: Tasks where visit order is FLEXIBLE (e.g., "collect all items", "visit all rooms")
NOT for: Tasks with FIXED order (e.g., "go to A then B then C")
Computational complexity: O(2^n) optimal, but fast up to ~20 waypoints with Gurobi
Usage: from planning_apis.milp_tsp import solve_sequence as solve_tsp
Example:
    waypoints = [(x1,y1), (x2,y2), (x3,y3)]
    optimal_order = solve_tsp(waypoints, start_idx=0)  # Returns [0, 2, 1]
    ordered_waypoints = [waypoints[i] for i in optimal_order]
""",

    "astar": """A* grid-based path planner for GLOBAL NAVIGATION between rooms.
Purpose: Find collision-free path between two points on the map.
Input: start (x,y), goal (x,y), env (with binary_map, is_navigable method)
Output: (N, 2) numpy array of waypoints forming collision-free path
Best for: Medium-range navigation (room to room), static obstacles
NOT for: Local refinement within a room (use RRT instead)
Computational complexity: O(n log n) where n is number of grid cells
Usage: from planning_apis.astar import solve_sequence as solve_astar
Example:
    path = solve_astar(env, start=(0, 0), goal=(10, 5))
    # IMPORTANT: env must be the FIRST argument
    # Returns: array([[0, 0], [1, 0], [2, 1], ..., [10, 5]])
""",

    "rrt": """RRT (Rapidly-exploring Random Tree) for SAMPLING-BASED NAVIGATION.
Purpose: Navigate using sampling-based approach, good for complex environments.
Input: env (environment object), start (x,y), goal (x,y)
Output: (N, 2) numpy array of waypoints forming path
Best for: Medium to long-range navigation, complex obstacle environments
Computational complexity: O(n) where n is number of samples
Usage: from planning_apis.rrt import solve_sequence as solve_rrt
Example:
    # RRT can handle both local and global navigation
    path = solve_rrt(env, start=(0, 0), goal=(10, 5))
    # IMPORTANT: env must be the FIRST argument
    # Returns: array([[0, 0], [0.5, 0.3], [1.2, 0.8], ..., [10, 5]])
""",

    "straight_line": """Simple straight-line path (baseline).
Purpose: Direct line from start to goal (no obstacle avoidance).
Input: start (x,y), goal (x,y)
Output: (2, 2) numpy array with [start, goal]
Best for: Testing, simple cases with no obstacles, or as fallback
NOT for: Real navigation with obstacles
Computational complexity: O(1)
Usage: from planning_apis.straight_line import solve_sequence as solve_straight
Example:
    path = solve_straight(start=(0, 0), goal=(10, 5))
    # Returns: array([[0, 0], [10, 5]])
""",

    "rrt_star": """RRT* (RRT-star) - Optimal sampling-based path planner.
Purpose: Find asymptotically optimal paths in complex environments.
Input: start (x,y), goal (x,y), env (with is_navigable method)
Output: (N, 2) numpy array of waypoints forming near-optimal path
Best for: Complex obstacle environments, when path quality matters more than planning time
Advantages over RRT: Rewiring creates better paths, converges to optimal solution
NOT for: Real-time planning (slower than RRT), simple environments (use A* instead)
Computational complexity: O(n log n) where n is number of samples
Usage: from planning_apis.rrt_star import solve_sequence as solve_rrt_star
Example:
    path = solve_rrt_star(start=(0, 0), goal=(10, 5), env=env, max_iterations=5000)
    # Returns: optimized path with rewiring
""",

    "prm": """PRM (Probabilistic Roadmap) - Multi-query sampling-based planner.
Purpose: Build reusable roadmap for multiple planning queries in same environment.
Input: env (for roadmap building), start (x,y), goal (x,y) for queries
Output: (N, 2) numpy array of waypoints through pre-built roadmap
Best for: Multiple queries in same environment, complex spaces, repeated navigation
Advantages: Amortizes cost over multiple queries, good for static environments
NOT for: Single queries (use RRT/A*), dynamic environments
Computational complexity: O(n^2) for building roadmap, O(k log k) per query
Usage: from planning_apis.prm import solve_sequence as solve_prm
Example:
    # Build roadmap once
    roadmap = build_roadmap(env, num_samples=1000)
    # Use for multiple queries
    path1 = solve_prm(env, start=pos1, goal=pos2, roadmap=roadmap)
    path2 = solve_prm(env, start=pos3, goal=pos4, roadmap=roadmap)
""",

    "potential_fields": """Artificial Potential Fields - Reactive gradient-based planner.
Purpose: Real-time reactive navigation using attractive and repulsive forces.
Input: start (x,y), goal (x,y), env (with obstacles and is_navigable)
Output: (N, 2) numpy array of smooth trajectory following force gradients
Best for: Real-time reactive navigation, smooth trajectories, dynamic obstacles
Advantages: Fast, smooth paths, intuitive, good for local navigation
Limitations: Can get stuck in local minima, not complete, may fail even if path exists
NOT for: Guaranteed completeness, complex cluttered environments with many local minima
Computational complexity: O(k*m) where k is iterations, m is obstacles
Usage: from planning_apis.potential_fields import solve_sequence as solve_potential_fields
Example:
    path = solve_potential_fields(
        env, start=(0,0), goal=(10,5),
        k_att=1.0,      # Attractive gain
        k_rep=10.0,     # Repulsive gain
        d_influence=2.0 # Obstacle influence distance
    )
"""
}


# Use case patterns for common task types
use_case_patterns = {
    "fixed_order_navigation": """
Task: Navigate through waypoints in FIXED order (e.g., "Go to A, then B, then C")
APIs to use: A* (or RRT for local refinement)
Strategy:
    1. Waypoints already in correct order
    2. For each consecutive pair, use A* to find path
    3. Optionally use RRT for local refinement at each waypoint
Example code structure:
    paths = []
    for i in range(len(waypoints) - 1):
        path = solve_astar(waypoints[i], waypoints[i+1], env)
        paths.append(path)
    full_path = concatenate(paths)
""",

    "flexible_order_collection": """
Task: Visit multiple locations with FLEXIBLE order (e.g., "Collect all bottles", "Visit all rooms")
APIs to use: MILP TSP + A* (+ optional RRT)
Strategy:
    1. Use MILP TSP to find optimal visit order
    2. Use A* to plan paths between ordered waypoints
    3. Optionally use RRT for local approach at each waypoint
Example code structure:
    # Step 1: Optimize order
    optimal_order = solve_tsp(waypoint_positions, start_idx=0)
    ordered_waypoints = [waypoint_positions[i] for i in optimal_order]

    # Step 2: Plan paths
    paths = []
    for i in range(len(ordered_waypoints) - 1):
        path = solve_astar(ordered_waypoints[i], ordered_waypoints[i+1], env)
        paths.append(path)

    full_path = concatenate(paths)
""",

    "hierarchical_navigation": """
Task: Navigate to general area, then precise location (e.g., "Go to kitchen, then to fridge")
APIs to use: A* (global) + RRT (local)
Strategy:
    1. Use A* to navigate to room/area
    2. Use RRT to navigate within room to specific object
Example code structure:
    # Step 1: Global navigation to kitchen area
    kitchen_entry = (kitchen_x, kitchen_y)  # Entry point of kitchen
    global_path = solve_astar(start, kitchen_entry, env)

    # Step 2: Local navigation within kitchen to fridge
    fridge_pos = (fridge_x, fridge_y)
    local_path = solve_rrt(
        start=kitchen_entry,
        goal=fridge_pos,
        bounds={'x_min': kitchen_bounds...},
        collision_fn=lambda p: not env.is_navigable(p)
    )

    full_path = concatenate([global_path, local_path])
""",

    "multi_query_navigation": """
Task: Multiple navigation queries in same environment (e.g., "Patrol between 5 checkpoints repeatedly")
APIs to use: PRM
Strategy:
    1. Build roadmap once at beginning
    2. Use roadmap for all subsequent queries
    3. Amortize roadmap building cost over many queries
Example code structure:
    # Build roadmap once (expensive, but reusable)
    roadmap = build_roadmap(env, num_samples=1000, k_neighbors=10)

    # Use for multiple queries (cheap)
    paths = []
    for i in range(len(waypoints) - 1):
        path = solve_prm(
            env,
            start=waypoints[i],
            goal=waypoints[i+1],
            roadmap=roadmap  # Reuse roadmap
        )
        paths.append(path)

    full_path = concatenate(paths)
""",

    "optimal_path_quality": """
Task: Find near-optimal path when quality matters (e.g., "Find shortest path through complex warehouse")
APIs to use: RRT* or PRM
Strategy:
    1. Use RRT* for single query with path optimization
    2. Or use PRM with dense sampling for high-quality roadmap
Example code structure:
    # Option 1: RRT* with many iterations
    path = solve_rrt_star(
        env,
        start=start_pos,
        goal=goal_pos,
        max_iterations=10000,  # More iterations = better quality
        rewire_radius=1.5
    )

    # Option 2: Dense PRM
    roadmap = build_roadmap(env, num_samples=5000, k_neighbors=15)
    path = solve_prm(env, start=start_pos, goal=goal_pos, roadmap=roadmap)
""",

    "reactive_navigation": """
Task: Fast reactive navigation with smooth trajectories (e.g., "Follow person", "Avoid moving obstacles")
APIs to use: Potential Fields
Strategy:
    1. Use attractive force toward goal
    2. Use repulsive forces from obstacles
    3. Tune gains for smooth behavior
Example code structure:
    path = solve_potential_fields(
        env,
        start=current_position,
        goal=target_position,
        k_att=1.0,        # Attractive gain (higher = stronger pull to goal)
        k_rep=10.0,       # Repulsive gain (higher = stronger push from obstacles)
        d_influence=2.0,  # Obstacle influence distance
        step_size=0.1,    # Smaller = smoother but slower
        goal_tolerance=0.3
    )

    # Note: May get stuck in local minima - use escape mechanism
"""
}


def get_api_description(api_name: str) -> str:
    """Get description for specific API."""
    return api_descriptions.get(api_name.lower(), f"API '{api_name}' not found")


def get_all_api_names() -> list:
    """Get list of all available API names."""
    return list(api_descriptions.keys())


def format_api_list_for_prompt() -> str:
    """
    Format API list for LLM prompt.

    Returns formatted string describing all available APIs.
    """
    prompt = "Available Planning APIs:\n"
    prompt += "=" * 70 + "\n\n"

    for name, desc in api_descriptions.items():
        prompt += f"**{name.upper()}**:\n{desc}\n\n"

    prompt += "\n" + "=" * 70 + "\n"
    prompt += "Common Use Case Patterns:\n"
    prompt += "=" * 70 + "\n\n"

    for pattern_name, pattern_desc in use_case_patterns.items():
        prompt += f"**{pattern_name}**:\n{pattern_desc}\n\n"

    return prompt


def create_stage1_prompt(task_description: str, available_locations: dict) -> str:
    """
    Create Stage 1 prompt: API selection.

    Args:
        task_description: Natural language task
        available_locations: Dict with 'rooms' and 'objects' lists

    Returns:
        Prompt string for API selection
    """
    prompt = f"""You are an expert robotics path planning system. Analyze the following navigation task and choose the appropriate planning APIs.

TASK:
{task_description}

AVAILABLE LOCATIONS:
Rooms: {', '.join(available_locations.get('rooms', []))}
Objects: {', '.join(available_locations.get('objects', [])[:20])}{'...' if len(available_locations.get('objects', [])) > 20 else ''}

{format_api_list_for_prompt()}

ANALYSIS STEPS:
1. Determine if waypoint order is FIXED or FLEXIBLE
   - Fixed: "Go to A then B then C" → Don't use TSP
   - Flexible: "Collect all items", "Visit all rooms" → Use TSP

2. Determine navigation scale:
   - Global (room to room) → Use A*
   - Local (within room) → Use RRT
   - Both → Use A* then RRT

3. Choose 1-3 APIs that best solve this task

OUTPUT FORMAT:
Provide your analysis and API selection in this format:

```analysis
Task type: [fixed_order_navigation | flexible_order_collection | hierarchical_navigation]
Waypoint order: [fixed | flexible]
Navigation scale: [global | local | hierarchical]
Reasoning: [Your reasoning for API choices]
```

```answer
ANSWER=['api1', 'api2']
```

Example outputs:
- Fixed order task → ANSWER=['astar']
- Flexible order collection → ANSWER=['milp_tsp', 'astar']
- Hierarchical navigation → ANSWER=['astar', 'rrt']
"""
    return prompt


def create_stage2_prompt(
    task_description: str,
    selected_apis: List[str],
    waypoint_info: dict,
    env_info: dict
) -> str:
    """
    Create Stage 2 prompt: Code generation.

    Args:
        task_description: Natural language task
        selected_apis: APIs chosen in Stage 1
        waypoint_info: Dict with waypoint names and positions
        env_info: Environment info (bounds, resolution, etc.)

    Returns:
        Prompt string for code generation
    """
    # Format waypoint information
    waypoints_str = ""
    for name, pos in waypoint_info.items():
        waypoints_str += f"    '{name}': ({pos[0]:.2f}, {pos[1]:.2f}),\n"

    # API imports
    imports = []
    for api in selected_apis:
        if api == 'milp_tsp':
            imports.append("from planning_apis.milp_tsp import solve_sequence as solve_tsp")
        elif api == 'astar':
            imports.append("from planning_apis.astar import solve_sequence as solve_astar")
        elif api == 'rrt':
            imports.append("from planning_apis.rrt import solve_sequence as solve_rrt")
        elif api == 'rrt_star':
            imports.append("from planning_apis.rrt_star import solve_sequence as solve_rrt_star")
        elif api == 'prm':
            imports.append("from planning_apis.prm import solve_sequence as solve_prm")
            imports.append("from planning_apis.prm import build_roadmap")
        elif api == 'potential_fields':
            imports.append("from planning_apis.potential_fields import solve_sequence as solve_potential_fields")
        elif api == 'straight_line':
            imports.append("from planning_apis.straight_line import solve_sequence as solve_straight")

    imports_str = "\n".join(imports)

    prompt = f"""You are generating Python code for a robot navigation task. Write a complete, executable Python function that solves the task using the selected planning APIs.

TASK:
{task_description}

SELECTED APIS:
{', '.join(selected_apis)}

WAYPOINT POSITIONS:
{{
{waypoints_str}}}

ENVIRONMENT INFO:
- Map bounds: x=[{env_info['x_min']:.1f}, {env_info['x_max']:.1f}], y=[{env_info['y_min']:.1f}, {env_info['y_max']:.1f}]
- Map resolution: {env_info['map_resolution']} m/pixel
- Binary map available: env.binary_map (255=navigable, 0=obstacle)
- Collision check: env.is_navigable((x, y)) → True/False

REQUIRED IMPORTS:
```python
import numpy as np
{imports_str}
```

FUNCTION SIGNATURE:
```python
def find_path(env, waypoint_positions):
    '''
    Find path for navigation task.

    Args:
        env: Environment object with:
            - binary_map: (H, W) numpy array
            - is_navigable(pos): Check if position is navigable
            - x_min, x_max, y_min, y_max: Map bounds
            - map_resolution: meters per pixel
        waypoint_positions: Dict mapping waypoint names to (x, y) tuples

    Returns:
        path: (N, 2) numpy array of waypoints from start to goal
    '''
    # YOUR CODE HERE
    pass
```

CODING GUIDELINES:
1. Use the selected APIs ({', '.join(selected_apis)})
2. Handle waypoint ordering if needed (TSP for flexible order)
3. Concatenate paths from multiple segments using np.vstack()
4. Return final path as (N, 2) numpy array
5. Add error handling for edge cases
6. Include brief comments explaining strategy

API USAGE EXAMPLES:
**CRITICAL**: Always pass `env` as the FIRST argument to planning APIs!

```python
# Correct usage:
path1 = solve_astar(env, start=pos1, goal=pos2)
path2 = solve_rrt(env, start=pos2, goal=pos3)

# WRONG - DO NOT DO THIS:
# path = solve_astar(env.binary_map, start=pos1, goal=pos2)  # WRONG!
# path = solve_rrt(env.binary_map, start=pos1, goal=pos2)    # WRONG!
```

Generate the complete `find_path()` function inside a ```python code block:
"""
    return prompt


if __name__ == "__main__":
    print("="*70)
    print("PLANNING API DESCRIPTIONS")
    print("="*70)
    print(format_api_list_for_prompt())

    print("\n" + "="*70)
    print("EXAMPLE STAGE 1 PROMPT")
    print("="*70)
    task = "Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room"
    locations = {
        'rooms': ['kitchen', 'living_room', 'bedroom', 'garage'],
        'objects': ['refrigerator', 'coffee_table', 'bottle_1', 'bottle_2', 'bed']
    }
    print(create_stage1_prompt(task, locations))
