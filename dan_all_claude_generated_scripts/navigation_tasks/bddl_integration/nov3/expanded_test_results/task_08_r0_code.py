import numpy as np
from planning_apis.milp_tsp import solve_sequence as solve_tsp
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
    # Define the waypoints for the task
    waypoints = [
        waypoint_positions['hamper'],
        waypoint_positions['bathroom_floor'],
        waypoint_positions['laundry_room'],
        waypoint_positions['washing_machine']
    ]

    # Solve the TSP to find the optimal order to visit the waypoints
    try:
        ordered_indices = solve_tsp(env, waypoints)
    except Exception as e:
        raise RuntimeError(f"Failed to solve TSP: {e}")

    # Reorder waypoints according to TSP solution
    ordered_waypoints = [waypoints[i] for i in ordered_indices]

    # Initialize the path with the starting point (bedroom)
    current_position = waypoint_positions['bedroom']
    full_path = [current_position]

    # Plan path between each pair of waypoints using A* or RRT
    for next_position in ordered_waypoints:
        try:
            # Use A* for path planning between waypoints
            segment_path = solve_astar(env, start=current_position, goal=next_position)
        except Exception as e:
            # If A* fails, try RRT as a fallback
            try:
                segment_path = solve_rrt(env, start=current_position, goal=next_position)
            except Exception as e:
                raise RuntimeError(f"Failed to find path from {current_position} to {next_position}: {e}")

        # Append the segment path to the full path
        full_path.extend(segment_path[1:])  # Avoid duplicating the start point

        # Update the current position
        current_position = next_position

    # Convert the full path to a numpy array
    return np.array(full_path)