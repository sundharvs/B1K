import numpy as np
from planning_apis.astar import solve_sequence as solve_astar
from planning_apis.rrt import solve_sequence as solve_rrt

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
    # Extract waypoints
    mailbox_pos = waypoint_positions['mailbox']
    kitchen_pos = waypoint_positions['kitchen']
    counter_pos = waypoint_positions['counter']

    # Initialize path list
    full_path = []

    # Plan path from mailbox to kitchen using A* algorithm
    try:
        path_to_kitchen = solve_astar(env, start=mailbox_pos, goal=kitchen_pos)
        if path_to_kitchen is None:
            raise ValueError("A* failed to find a path from mailbox to kitchen.")
        full_path.append(path_to_kitchen)
    except Exception as e:
        print(f"Error planning path from mailbox to kitchen: {e}")
        return None

    # Plan path from kitchen to counter using RRT algorithm
    try:
        path_to_counter = solve_rrt(env, start=kitchen_pos, goal=counter_pos)
        if path_to_counter is None:
            raise ValueError("RRT failed to find a path from kitchen to counter.")
        full_path.append(path_to_counter)
    except Exception as e:
        print(f"Error planning path from kitchen to counter: {e}")
        return None

    # Concatenate paths from multiple segments
    if full_path:
        final_path = np.vstack(full_path)
    else:
        final_path = np.array([])

    return final_path