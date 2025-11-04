"""
Hierarchical Planning API Descriptions for LLM Prompts

Enhanced descriptions for hierarchical navigation:
- A* for room-to-room (inter-room) navigation
- RRT for object navigation within rooms (intra-room)
"""

from typing import List, Dict
from planning_api_descriptions import api_descriptions as base_api_descriptions

# Enhanced API descriptions with hierarchical guidance
api_descriptions = base_api_descriptions.copy()

# Override A* description to emphasize room-to-room usage
api_descriptions["astar"] = """A* grid-based path planner for INTER-ROOM (room-to-room) NAVIGATION.
Purpose: Find collision-free path between ROOMS or distant waypoints.
Input: env, start (x,y), goal (x,y)
Output: (N, 2) numpy array of waypoints forming collision-free path
**HIERARCHICAL USAGE**: Use A* for navigating BETWEEN rooms (e.g., kitchen → living_room)
Best for: Global navigation across the map, room-to-room movement
NOT for: Local precision navigation within a single room (use RRT instead)
Computational complexity: O(n log n) where n is number of grid cells
Usage: from planning_apis.astar import solve_sequence as solve_astar
Example:
    # Navigate from kitchen to living room
    kitchen_pos = waypoint_positions['kitchen']
    living_room_pos = waypoint_positions['living_room']
    path = solve_astar(env, start=kitchen_pos, goal=living_room_pos)
    # IMPORTANT: env must be the FIRST argument
"""

# Override RRT description to emphasize within-room usage
api_descriptions["rrt"] = """RRT (Rapidly-exploring Random Tree) for INTRA-ROOM (within-room) NAVIGATION.
Purpose: Precise navigation to objects/furniture WITHIN a room using sampling.
Input: env, start (x,y), goal (x,y)
Output: (N, 2) numpy array of waypoints forming path
**HIERARCHICAL USAGE**: Use RRT for navigating to specific objects WITHIN a room (e.g., within kitchen → refrigerator)
Best for: Local precision navigation, approaching furniture/objects within a room
NOT for: Long-distance room-to-room navigation (use A* instead)
Computational complexity: O(n) where n is number of samples
Usage: from planning_apis.rrt import solve_sequence as solve_rrt
Example:
    # Navigate within living room to coffee table
    living_room_entry = waypoint_positions['living_room']
    coffee_table_pos = waypoint_positions['coffee_table']
    path = solve_rrt(env, start=living_room_entry, goal=coffee_table_pos)
    # IMPORTANT: env must be the FIRST argument
"""


# Enhanced use case patterns with hierarchical emphasis
hierarchical_use_case_patterns = {
    "hierarchical_inter_room_navigation": """
Task: Navigate BETWEEN ROOMS (e.g., "Go from kitchen to living room", "Move from bedroom to garage")
APIs to use: **A*** (for room-to-room navigation)
Strategy:
    1. Identify source and destination ROOMS
    2. Use A* to navigate between room centers/entry points
    3. This is INTER-ROOM (between rooms) navigation
Example code structure:
    # Get room positions
    source_room_pos = waypoint_positions['kitchen']
    dest_room_pos = waypoint_positions['living_room']

    # Use A* for room-to-room navigation
    path = solve_astar(env, start=source_room_pos, goal=dest_room_pos)
""",

    "hierarchical_intra_room_navigation": """
Task: Navigate to object/furniture WITHIN a room (e.g., "Go to the fridge" when already in kitchen, "Approach the coffee table" when in living room)
APIs to use: **RRT** (for within-room navigation)
Strategy:
    1. Start position is already within the target room
    2. Goal is a specific object/furniture in the same room
    3. Use RRT for precise local navigation
    4. This is INTRA-ROOM (within room) navigation
Example code structure:
    # Already in kitchen, navigate to refrigerator
    current_pos = waypoint_positions['kitchen']  # or robot's current position
    fridge_pos = waypoint_positions['refrigerator']

    # Use RRT for within-room navigation
    path = solve_rrt(env, start=current_pos, goal=fridge_pos)
""",

    "hierarchical_combined_navigation": """
Task: Navigate from one room to an object in another room (e.g., "Go to the fridge in the kitchen from the living room", "Get the mail from the mailbox outside")
APIs to use: **A*** (inter-room) + **RRT** (intra-room)
Strategy:
    1. First, use A* to navigate BETWEEN rooms (inter-room)
    2. Then, use RRT to navigate to specific object WITHIN destination room (intra-room)
    3. Concatenate the two path segments
Example code structure:
    # Scenario: Robot in living room, needs to go to fridge in kitchen
    start_room = waypoint_positions['living_room']
    dest_room = waypoint_positions['kitchen']
    target_object = waypoint_positions['refrigerator']

    # Step 1: A* from living room to kitchen (inter-room)
    inter_room_path = solve_astar(env, start=start_room, goal=dest_room)

    # Step 2: RRT from kitchen entry to refrigerator (intra-room)
    kitchen_entry = inter_room_path[-1]  # Last point of inter-room path
    intra_room_path = solve_rrt(env, start=kitchen_entry, goal=target_object)

    # Step 3: Combine paths
    # Remove duplicate point where paths meet
    full_path = np.vstack([inter_room_path, intra_room_path[1:]])
""",

    "hierarchical_multi_room_multi_object": """
Task: Visit multiple objects across multiple rooms (e.g., "Get bottles from fridge in kitchen, then put them on coffee table in living room")
APIs to use: **A*** (inter-room) + **RRT** (intra-room) for each segment
Strategy:
    1. Break task into segments: room transitions and object approaches
    2. Use A* for room-to-room navigation
    3. Use RRT for within-room object approach
    4. Chain all segments together
Example code structure:
    # Scenario: Start in bedroom → kitchen (to fridge) → living room (to coffee table)

    # Segment 1: Bedroom to kitchen (inter-room with A*)
    seg1 = solve_astar(env,
                       start=waypoint_positions['bedroom'],
                       goal=waypoint_positions['kitchen'])

    # Segment 2: Kitchen entry to refrigerator (intra-room with RRT)
    seg2 = solve_rrt(env,
                     start=seg1[-1],
                     goal=waypoint_positions['refrigerator'])

    # Segment 3: Back to kitchen center (intra-room with RRT)
    seg3 = solve_rrt(env,
                     start=seg2[-1],
                     goal=waypoint_positions['kitchen'])

    # Segment 4: Kitchen to living room (inter-room with A*)
    seg4 = solve_astar(env,
                       start=seg3[-1],
                       goal=waypoint_positions['living_room'])

    # Segment 5: Living room entry to coffee table (intra-room with RRT)
    seg5 = solve_rrt(env,
                     start=seg4[-1],
                     goal=waypoint_positions['coffee_table'])

    # Combine all segments (remove duplicate connection points)
    full_path = np.vstack([seg1, seg2[1:], seg3[1:], seg4[1:], seg5[1:]])
""",

    "hierarchical_with_tsp": """
Task: Visit multiple objects in optimal order across rooms (e.g., "Collect all papers from different rooms")
APIs to use: **MILP TSP** (ordering) + **A*** (inter-room) + **RRT** (intra-room)
Strategy:
    1. Use TSP to determine optimal visit order
    2. For each transition, determine if it's inter-room or intra-room
    3. Use A* for room-to-room transitions
    4. Use RRT for within-room object approaches
Example code structure:
    # Get all target positions
    targets = ['paper_1', 'paper_2', 'paper_3']  # In different rooms
    positions = [waypoint_positions[t] for t in targets]

    # Step 1: Optimize order with TSP
    optimal_order = solve_tsp(positions, start_idx=0)
    ordered_targets = [targets[i] for i in optimal_order]

    # Step 2: Navigate through ordered targets
    paths = []
    current_pos = waypoint_positions['bedroom']  # Starting position

    for target_name in ordered_targets:
        target_pos = waypoint_positions[target_name]
        target_room = get_room_for_object(target_name)
        current_room = get_room_for_position(current_pos)

        if target_room != current_room:
            # Inter-room: use A* to room, then RRT to object
            room_pos = waypoint_positions[target_room]
            inter_path = solve_astar(env, start=current_pos, goal=room_pos)
            intra_path = solve_rrt(env, start=inter_path[-1], goal=target_pos)
            paths.extend([inter_path, intra_path[1:]])
        else:
            # Intra-room: use RRT within same room
            intra_path = solve_rrt(env, start=current_pos, goal=target_pos)
            paths.append(intra_path)

        current_pos = target_pos

    # Combine all paths
    full_path = np.vstack(paths)
"""
}


def create_hierarchical_stage1_prompt(
    task_description: str,
    available_locations: dict,
    hierarchical_info: dict = None
) -> str:
    """
    Create Stage 1 prompt with hierarchical navigation guidance.

    Args:
        task_description: Natural language task
        available_locations: Dict with 'rooms', 'objects', 'room_objects' mapping
        hierarchical_info: Optional dict with room-object relationships

    Returns:
        Prompt string for API selection
    """
    # Format hierarchical structure
    hierarchical_str = ""
    if hierarchical_info and 'room_objects' in hierarchical_info:
        hierarchical_str = "\n\nHIERARCHICAL STRUCTURE (Room → Objects):\n"
        for room, objects in hierarchical_info['room_objects'].items():
            obj_list = ', '.join(objects[:5])
            if len(objects) > 5:
                obj_list += f" ... ({len(objects)} total)"
            hierarchical_str += f"  {room}: [{obj_list}]\n"

    # Format API descriptions
    api_desc_str = "Available Planning APIs:\n"
    api_desc_str += "=" * 70 + "\n\n"
    for name, desc in api_descriptions.items():
        api_desc_str += f"**{name.upper()}**:\n{desc}\n\n"

    # Format hierarchical use cases
    use_case_str = "\n" + "=" * 70 + "\n"
    use_case_str += "HIERARCHICAL NAVIGATION PATTERNS:\n"
    use_case_str += "=" * 70 + "\n\n"
    for pattern_name, pattern_desc in hierarchical_use_case_patterns.items():
        use_case_str += f"**{pattern_name}**:\n{pattern_desc}\n\n"

    prompt = f"""You are an expert robotics path planning system with HIERARCHICAL NAVIGATION capabilities.

The environment has a HIERARCHICAL STRUCTURE:
- ROOMS (top level): kitchen, living_room, bedroom, etc.
- OBJECTS/FURNITURE (within rooms): refrigerator (in kitchen), coffee_table (in living_room), etc.

HIERARCHICAL NAVIGATION STRATEGY:
1. **A*** for INTER-ROOM navigation (between different rooms)
2. **RRT** for INTRA-ROOM navigation (to objects within a room)
3. Combine A* and RRT when crossing room boundaries

TASK:
{task_description}

AVAILABLE LOCATIONS:
Rooms: {', '.join(available_locations.get('rooms', []))}
Objects: {', '.join(available_locations.get('objects', [])[:20])}{'...' if len(available_locations.get('objects', [])) > 20 else ''}
{hierarchical_str}

{api_desc_str}
{use_case_str}

ANALYSIS STEPS:
1. **Identify all waypoints mentioned in the task**
   - Which are rooms? Which are objects?
   - Which room does each object belong to?

2. **Determine navigation type:**
   - INTER-ROOM: Waypoints are in different rooms → Use **A***
   - INTRA-ROOM: Waypoints are in same room → Use **RRT**
   - COMBINED: Need both room transition and object approach → Use **A* + RRT**

3. **Determine if ordering matters:**
   - FIXED order (e.g., "go to A then B then C") → Don't use TSP
   - FLEXIBLE order (e.g., "collect all items") → Use **MILP TSP** first

4. **Select 1-3 APIs:**
   - Simple inter-room only → ['astar']
   - Simple intra-room only → ['rrt']
   - Combined hierarchical → ['astar', 'rrt']
   - Flexible order + hierarchical → ['milp_tsp', 'astar', 'rrt']

OUTPUT FORMAT:
Provide your analysis and API selection:

```analysis
Task type: [hierarchical_inter_room | hierarchical_intra_room | hierarchical_combined | hierarchical_with_tsp]
Waypoints identified:
  - Rooms: [list rooms]
  - Objects: [list objects and their parent rooms]
Navigation segments:
  - Inter-room (A*): [list room-to-room transitions]
  - Intra-room (RRT): [list within-room object approaches]
Waypoint order: [fixed | flexible]
Reasoning: [Your reasoning for API choices]
```

```answer
ANSWER=['api1', 'api2']
```

Example outputs:
- "Go from kitchen to living room" → ANSWER=['astar']
- "Go to the fridge" (already in kitchen) → ANSWER=['rrt']
- "Go to the fridge in the kitchen" (from another room) → ANSWER=['astar', 'rrt']
- "Collect all papers from different rooms" → ANSWER=['milp_tsp', 'astar', 'rrt']
"""
    return prompt


def create_hierarchical_stage2_prompt(
    task_description: str,
    selected_apis: List[str],
    waypoint_info: dict,
    env_info: dict,
    hierarchical_info: dict = None
) -> str:
    """
    Create Stage 2 prompt with hierarchical navigation guidance.

    Args:
        task_description: Natural language task
        selected_apis: APIs chosen in Stage 1
        waypoint_info: Dict with waypoint names and positions
        env_info: Environment info (bounds, resolution, etc.)
        hierarchical_info: Optional dict with room-object relationships

    Returns:
        Prompt string for code generation
    """
    # Format waypoint information with hierarchical context
    waypoints_str = ""
    for name, pos in waypoint_info.items():
        # Add room context if available
        room_info = ""
        if hierarchical_info and 'object_rooms' in hierarchical_info:
            if name in hierarchical_info['object_rooms']:
                parent_room = hierarchical_info['object_rooms'][name]
                room_info = f"  # in {parent_room}"
        waypoints_str += f"    '{name}': ({pos[0]:.2f}, {pos[1]:.2f}),{room_info}\n"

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

    # Hierarchical guidance based on selected APIs
    hierarchical_guidance = ""
    if 'astar' in selected_apis and 'rrt' in selected_apis:
        hierarchical_guidance = """
HIERARCHICAL NAVIGATION GUIDANCE:
Since you selected both A* and RRT, you should use:
- **A*** for INTER-ROOM navigation (moving between rooms)
- **RRT** for INTRA-ROOM navigation (approaching objects within a room)

Pattern:
1. Use A* to navigate from source room to destination room
2. Use RRT to navigate from room entry point to specific object within that room
3. Concatenate paths: np.vstack([astar_path, rrt_path[1:]])  # Remove duplicate connection point

Example:
    # Inter-room: Use A* to navigate to destination room
    inter_room_path = solve_astar(env, start=source_room_pos, goal=dest_room_pos)

    # Intra-room: Use RRT to approach object within room
    intra_room_path = solve_rrt(env, start=inter_room_path[-1], goal=object_pos)

    # Combine (remove duplicate point)
    full_path = np.vstack([inter_room_path, intra_room_path[1:]])
"""

    prompt = f"""You are generating Python code for HIERARCHICAL robot navigation. Write a complete, executable Python function that uses the selected planning APIs with hierarchical strategy.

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
{hierarchical_guidance}

FUNCTION SIGNATURE:
```python
def find_path(env, waypoint_positions):
    '''
    Find path for hierarchical navigation task.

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
1. Use **A*** for INTER-ROOM (room-to-room) navigation
2. Use **RRT** for INTRA-ROOM (within-room object approach) navigation
3. Concatenate paths using np.vstack() and avoid duplicating connection points
4. Return final path as (N, 2) numpy array
5. Add comments explaining inter-room vs intra-room segments
6. Handle edge cases (waypoint not found, etc.)

API USAGE CRITICAL RULES:
**ALWAYS pass `env` as the FIRST argument to planning APIs!**

```python
# CORRECT usage:
path1 = solve_astar(env, start=pos1, goal=pos2)  # ✓ env is first argument
path2 = solve_rrt(env, start=pos2, goal=pos3)    # ✓ env is first argument

# WRONG - DO NOT DO THIS:
# path = solve_astar(start=pos1, goal=pos2, env=env)  # ✗ WRONG ORDER!
# path = solve_rrt(pos1, pos2, env)                   # ✗ WRONG ORDER!
```

Generate the complete `find_path()` function inside a ```python code block:
"""
    return prompt


if __name__ == "__main__":
    print("="*70)
    print("HIERARCHICAL PLANNING API DESCRIPTIONS")
    print("="*70)

    print("\nHierarchical Use Case Patterns:")
    for name, desc in hierarchical_use_case_patterns.items():
        print(f"\n{name}:")
        print(desc)

    print("\n" + "="*70)
    print("EXAMPLE HIERARCHICAL STAGE 1 PROMPT")
    print("="*70)

    task = "Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room"
    locations = {
        'rooms': ['kitchen', 'living_room', 'bedroom', 'garage'],
        'objects': ['refrigerator', 'coffee_table', 'bottle_1', 'bottle_2', 'bed']
    }
    hierarchical_info = {
        'room_objects': {
            'kitchen': ['refrigerator', 'kitchen_cabinet', 'bottle_1', 'bottle_2'],
            'living_room': ['coffee_table', 'fireplace'],
            'bedroom': ['bed'],
            'garage': ['car']
        }
    }

    print(create_hierarchical_stage1_prompt(task, locations, hierarchical_info))
