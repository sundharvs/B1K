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
        # Define the sequence of waypoints for the task
        waypoints_sequence = [
            'refrigerator',  # Start at the refrigerator
            'kitchen',       # Move to the kitchen
            'refrigerator',  # Return to the refrigerator for the second bottle
            'kitchen',       # Move to the kitchen again
            'coffee_table',  # Move to the coffee table in the living room
            'living_room',   # Ensure the fridge is closed by returning to the living room
        ]

        # Initialize an empty list to store the complete path
        complete_path = []

        # Iterate over the waypoint sequence to generate paths between consecutive waypoints
        for i in range(len(waypoints_sequence) - 1):
            start = waypoint_positions[waypoints_sequence[i]]
            goal = waypoint_positions[waypoints_sequence[i + 1]]

            # Choose the planning algorithm based on the distance or other criteria
            if np.linalg.norm(np.array(start) - np.array(goal)) < 10:
                # Use A* for shorter paths
                path_segment = solve_astar(env, start=start, goal=goal)
            else:
                # Use RRT for longer paths
                path_segment = solve_rrt(env, start=start, goal=goal)

            # Check if a valid path was found
            if path_segment is None or len(path_segment) == 0:
                raise ValueError(f"Path not found between {start} and {goal}")

            # Append the path segment to the complete path
            if len(complete_path) == 0:
                complete_path = path_segment
            else:
                complete_path = np.vstack((complete_path, path_segment))

        return np.array(complete_path)

    except Exception as e:
        print(f"An error occurred during path planning: {e}")
        return np.array([])

# Example usage:
# env = ...  # Initialize your environment object
# waypoint_positions = {
#     'refrigerator': (-1.15, 18.02),
#     'kitchen': (-7.79, 24.09),
#     'coffee_table': (9.29, 18.79),
#     'living_room': (12.62, 22.34),
# }
# path = find_path(env, waypoint_positions)
# print(path)