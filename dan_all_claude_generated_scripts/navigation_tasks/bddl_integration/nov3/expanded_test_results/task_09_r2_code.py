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
    # Validate input waypoints
    if not waypoint_positions or len(waypoint_positions) < 2:
        raise ValueError("At least two waypoints are required to find a path.")

    # Extract the positions of the waypoints
    waypoints = list(waypoint_positions.values())

    # Solve the TSP to find the optimal order to visit all waypoints
    try:
        ordered_indices = solve_tsp(waypoints)  # Corrected: pass only waypoints
    except Exception as e:
        raise RuntimeError(f"Failed to solve TSP: {e}")

    # Reorder waypoints according to the TSP solution
    ordered_waypoints = [waypoints[i] for i in ordered_indices]

    # Initialize the complete path
    complete_path = []

    # Plan path between each consecutive pair of waypoints using A* algorithm
    for i in range(len(ordered_waypoints) - 1):
        start = ordered_waypoints[i]
        goal = ordered_waypoints[i + 1]
        try:
            segment_path = solve_astar(env, start=start, goal=goal)
            if segment_path is not None and len(segment_path) > 0:
                complete_path.append(segment_path)
        except Exception as e:
            raise RuntimeError(f"Failed to solve path from {start} to {goal}: {e}")

    # Concatenate all path segments into a single path
    if complete_path:
        final_path = np.vstack(complete_path)
    else:
        final_path = np.array([])

    return final_path