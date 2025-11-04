import numpy as np
from planning_apis.astar import solve_sequence as solve_astar
from planning_apis.rrt import solve_sequence as solve_rrt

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
    # Define the sequence of tasks
    tasks = [
        ('__start__', 'kitchen', 'refrigerator'),  # Move to kitchen and approach fridge
        ('refrigerator', 'living_room', 'coffee_table'),  # Move to living room and approach coffee table
        ('coffee_table', 'kitchen', 'refrigerator')  # Return to kitchen to close fridge
    ]

    full_path = None

    for start_room, dest_room, object_pos in tasks:
        # Inter-room navigation: Use A* to navigate to destination room
        inter_room_path = solve_astar(env, start=waypoint_positions[start_room], goal=waypoint_positions[dest_room])

        # Intra-room navigation: Use RRT to approach object within room
        intra_room_path = solve_rrt(env, start=inter_room_path[-1], goal=waypoint_positions[object_pos])

        # Combine paths, avoiding duplicate connection point
        if full_path is not None:
            full_path = np.vstack([full_path, inter_room_path[1:], intra_room_path[1:]])
        else:
            full_path = np.vstack([inter_room_path, intra_room_path[1:]])

    return full_path