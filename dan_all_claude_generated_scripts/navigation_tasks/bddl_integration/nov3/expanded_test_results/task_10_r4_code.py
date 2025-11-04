import numpy as np
from planning_apis.prm import solve_sequence as solve_prm
from planning_apis.prm import build_roadmap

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
    # Define the patrol sequence
    patrol_sequence = ['garage', 'bedroom', 'living_room', 'bedroom', 'garage']
    
    # Ensure all waypoints are navigable
    for waypoint in patrol_sequence:
        if not env.is_navigable(waypoint_positions[waypoint]):
            raise ValueError(f"Waypoint {waypoint} at {waypoint_positions[waypoint]} is not navigable.")
    
    # Build the roadmap for the environment
    roadmap = build_roadmap(env)
    
    # Initialize the complete path
    complete_path = np.empty((0, 2))
    
    # Perform 3 patrol loops
    for _ in range(3):
        # Extract the positions for the current patrol sequence
        waypoints = [waypoint_positions[wp] for wp in patrol_sequence]
        
        # Solve the path for the current patrol sequence
        try:
            path = solve_prm(env, waypoints, roadmap)
        except Exception as e:
            raise RuntimeError(f"Failed to find a path for the patrol sequence: {e}")
        
        # Ensure the path is a 2D array with two columns
        if path is not None and path.size > 0:
            path = np.atleast_2d(path)
            if path.shape[1] != 2:
                raise ValueError("Path returned by solve_prm does not have two columns.")
        else:
            raise RuntimeError("Path too short: 0 waypoints")
        
        # Concatenate the path to the complete path
        complete_path = np.vstack((complete_path, path))
    
    return complete_path