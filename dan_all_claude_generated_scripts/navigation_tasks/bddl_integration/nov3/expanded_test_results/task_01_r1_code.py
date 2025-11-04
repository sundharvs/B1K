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
        # Define the sequence of tasks
        sequence = [
            ('refrigerator', 'kitchen'),  # Move to the fridge
            ('kitchen', 'refrigerator'),  # Return to the fridge to pick the second bottle
            ('refrigerator', 'kitchen'),  # Move to the kitchen with the second bottle
            ('kitchen', 'coffee_table'),  # Move to the coffee table in the living room
            ('coffee_table', 'living_room'),  # Ensure the fridge is closed
            ('living_room', 'refrigerator')  # Return to the fridge to close it
        ]

        # Initialize an empty path
        full_path = np.empty((0, 2))

        # Iterate over the sequence and solve each segment
        for start_wp, goal_wp in sequence:
            start_pos = waypoint_positions[start_wp]
            goal_pos = waypoint_positions[goal_wp]

            # Validate positions
            if not env.is_navigable(start_pos) or not env.is_navigable(goal_pos):
                raise ValueError(f"Start or goal position is not navigable: {start_wp} to {goal_wp}")

            # Choose the planning algorithm based on the distance
            if np.linalg.norm(np.array(start_pos) - np.array(goal_pos)) < 5.0:
                # Use A* for shorter distances
                path_segment = solve_astar(env, start=start_pos, goal=goal_pos)
            else:
                # Use RRT for longer distances
                path_segment = solve_rrt(env, start=start_pos, goal=goal_pos)

            # Check if the path segment is valid
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Failed to find a path from {start_wp} to {goal_wp}")

            # Concatenate the path segment to the full path
            full_path = np.vstack((full_path, path_segment))

        return full_path

    except Exception as e:
        print(f"An error occurred during path planning: {e}")
        return None