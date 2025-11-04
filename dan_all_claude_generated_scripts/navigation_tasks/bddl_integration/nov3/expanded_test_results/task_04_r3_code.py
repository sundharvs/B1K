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
        # Validate input waypoints
        required_waypoints = ['car', 'bedroom', 'bed']
        if not all(waypoint in waypoint_positions for waypoint in required_waypoints):
            raise ValueError("Missing required waypoints in waypoint_positions")

        # Define the sequence of waypoints to visit
        waypoints_sequence = ['bedroom', 'bed']  # Approach the bedroom, then the bed (nightstand is near bed)

        # Initialize the path list
        full_path = []

        # Start from the initial position (assuming starting at 'car' position)
        current_position = waypoint_positions['car']

        # Iterate over the waypoints sequence
        for waypoint in waypoints_sequence:
            goal_position = waypoint_positions[waypoint]

            # Choose the planning algorithm based on the distance or complexity
            if np.linalg.norm(np.array(current_position) - np.array(goal_position)) > 10:
                # Use RRT for longer distances
                path_segment = solve_rrt(env, start=current_position, goal=goal_position)
            else:
                # Use A* for shorter, more precise paths
                path_segment = solve_astar(env, start=current_position, goal=goal_position)

            # Check if a valid path was found
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Failed to find a path to {waypoint}")

            # Append the path segment to the full path
            full_path.append(path_segment)

            # Update the current position
            current_position = goal_position

        # Concatenate all path segments into a single path
        if full_path:
            final_path = np.vstack(full_path)
        else:
            raise ValueError("No path segments were generated.")

        return final_path

    except Exception as e:
        print(f"An error occurred during path planning: {e}")
        return None