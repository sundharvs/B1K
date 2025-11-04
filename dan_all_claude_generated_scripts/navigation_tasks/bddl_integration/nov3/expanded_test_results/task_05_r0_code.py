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
    try:
        # Extract waypoints
        kitchen_pos = waypoint_positions['kitchen']
        refrigerator_pos = waypoint_positions['refrigerator']
        kitchen_counter_pos = waypoint_positions['kitchen_counter']

        # Define the sequence of waypoints to visit
        waypoints_sequence = [kitchen_pos, refrigerator_pos]

        # Initialize the complete path
        complete_path = []

        # Start from the initial position (assumed to be the first waypoint)
        current_pos = waypoints_sequence[0]

        # Iterate through the waypoints and plan paths between them
        for next_pos in waypoints_sequence[1:]:
            # Choose A* for the first segment and RRT for the second
            if next_pos == refrigerator_pos:
                path_segment = solve_rrt(env, start=current_pos, goal=next_pos)
            else:
                path_segment = solve_astar(env, start=current_pos, goal=next_pos)

            # Check if a valid path was found
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Path planning failed between {current_pos} and {next_pos}")

            # Append the path segment to the complete path
            complete_path.append(path_segment)

            # Update the current position
            current_pos = next_pos

        # Concatenate all path segments
        final_path = np.vstack(complete_path)

        return final_path

    except Exception as e:
        print(f"An error occurred during path planning: {e}")
        return np.array([])

# Example usage:
# env = ...  # Assume env is initialized with the necessary attributes
# waypoint_positions = {
#     'kitchen': (-7.79, 24.09),
#     'refrigerator': (-1.15, 18.02),
#     'kitchen_counter': (-7.79, 24.09),
# }
# path = find_path(env, waypoint_positions)
# print(path)