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
    sequence = [
        'garage',      # Start at the garage
        'car',         # Go to the car
        'sack',        # Pick up the sack (contains tomato and milk)
        'kitchen',     # Go to the kitchen
        'refrigerator' # Put items in the refrigerator
    ]

    # Initialize an empty list to store the complete path
    complete_path = []

    # Iterate over the sequence of waypoints
    for i in range(len(sequence) - 1):
        start = waypoint_positions[sequence[i]]
        goal = waypoint_positions[sequence[i + 1]]

        # Validate that start and goal are navigable
        if not env.is_navigable(start):
            raise ValueError(f"Start position is in obstacle: {start}")
        if not env.is_navigable(goal):
            raise ValueError(f"Goal position is in obstacle: {goal}")

        # Choose planning algorithm based on distance or other criteria
        try:
            if np.linalg.norm(np.array(start) - np.array(goal)) < 10:
                # Use A* for shorter distances
                path_segment = solve_astar(env, start=start, goal=goal)
            else:
                # Use RRT for longer distances with increased iterations
                path_segment = solve_rrt(env, start=start, goal=goal, max_iterations=20000)

            # Check if a valid path was found
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Failed to find path from {start} to {goal}")

        except ValueError as e:
            # If RRT fails, fall back to A*
            print(f"RRT failed: {e}. Falling back to A*.")
            path_segment = solve_astar(env, start=start, goal=goal)
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Failed to find path from {start} to {goal} using A* as fallback.")

        # Append the path segment to the complete path
        complete_path.append(path_segment)

    # Concatenate all path segments into a single path
    final_path = np.vstack(complete_path)

    # Return the final path as an (N, 2) numpy array
    return final_path