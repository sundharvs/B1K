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
    # Define the sequence of waypoints for the task
    sequence = ['mailbox', 'mail', 'coffee_table', 'living_room', 'mailbox']

    # Initialize an empty list to store the complete path
    complete_path = []

    # Iterate over the sequence of waypoints
    for i in range(len(sequence) - 1):
        start = waypoint_positions[sequence[i]]
        goal = waypoint_positions[sequence[i + 1]]

        # Attempt to use RRT first, then fallback to A* if RRT fails
        try:
            path_segment = solve_rrt(env, start=start, goal=goal)
            if path_segment is None or len(path_segment) == 0:
                raise ValueError("RRT failed to find a path")
        except ValueError:
            # Fallback to A* if RRT fails
            path_segment = solve_astar(env, start=start, goal=goal)
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Failed to find a path from {start} to {goal} using both RRT and A*")

        # Append the path segment to the complete path
        if len(complete_path) == 0:
            complete_path = path_segment
        else:
            complete_path = np.vstack((complete_path, path_segment))

    return np.array(complete_path)
