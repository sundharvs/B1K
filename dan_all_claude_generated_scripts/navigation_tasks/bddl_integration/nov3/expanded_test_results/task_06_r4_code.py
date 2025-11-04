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
        living_room = waypoint_positions['living_room']
        garage = waypoint_positions['garage']
        car = waypoint_positions['car']
        
        # Define intermediate goal near the toolbox
        toolbox = (-30.0, -15.0)  # Example position, adjust as needed

        # Plan path from living room to garage using A* (suitable for open spaces)
        path1 = solve_astar(env, start=living_room, goal=garage)
        if path1 is None or path1.shape[0] < 2 or path1.shape[1] != 2:
            raise ValueError("A* path planning failed or returned invalid path.")

        # Plan path from garage to toolbox using RRT (suitable for navigating tight spaces)
        path2 = solve_rrt(env, start=garage, goal=toolbox)
        if path2 is None or path2.shape[0] < 2 or path2.shape[1] != 2:
            raise ValueError("RRT path planning failed or returned invalid path.")

        # Concatenate paths
        full_path = np.vstack((path1, path2))

        return full_path

    except Exception as e:
        print(f"An error occurred during path planning: {e}")
        return np.empty((0, 2))

# Example usage:
# env = ...  # Initialize your environment object
# waypoint_positions = {
#     'living_room': (12.62, 22.34),
#     'garage': (-24.40, -7.76),
#     'car': (-14.89, -10.85),
# }
# path = find_path(env, waypoint_positions)
# print(path)