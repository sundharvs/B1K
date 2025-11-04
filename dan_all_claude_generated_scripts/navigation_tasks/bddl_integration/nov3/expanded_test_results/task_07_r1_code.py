import numpy as np
from planning_apis.milp_tsp import solve_sequence as solve_tsp
from planning_apis.astar import solve_sequence as solve_astar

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
    # Define the waypoints for the task
    waypoints = ['bedroom', 'kitchen', 'living_room', 'recycling_bin']
    
    # Extract positions for the waypoints
    positions = [waypoint_positions[wp] for wp in waypoints]
    
    # Solve the Traveling Salesman Problem to find the most efficient order
    try:
        # Correct the call to solve_tsp by passing only the positions
        ordered_indices = solve_tsp(positions)
    except Exception as e:
        raise RuntimeError(f"Failed to solve TSP: {e}")
    
    # Reorder the waypoints according to the TSP solution
    ordered_positions = [positions[i] for i in ordered_indices]
    
    # Initialize the complete path
    complete_path = np.empty((0, 2), dtype=float)
    
    # Plan paths between each consecutive pair of waypoints using A* algorithm
    for i in range(len(ordered_positions) - 1):
        start = ordered_positions[i]
        goal = ordered_positions[i + 1]
        
        try:
            segment_path = solve_astar(env, start=start, goal=goal)
        except Exception as e:
            raise RuntimeError(f"Failed to solve path from {start} to {goal}: {e}")
        
        # Concatenate the segment path to the complete path
        complete_path = np.vstack((complete_path, segment_path))
    
    return complete_path