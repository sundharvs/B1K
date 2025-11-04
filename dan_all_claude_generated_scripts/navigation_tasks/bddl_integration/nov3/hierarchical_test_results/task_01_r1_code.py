import numpy as np
from planning_apis.astar import solve_sequence as solve_astar
from planning_apis.rrt import solve_sequence as solve_rrt

def find_path(env, waypoint_positions):
    '''
    Find path for hierarchical navigation task.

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
    # Extract waypoint positions
    start_pos = waypoint_positions['__start__']
    refrigerator_pos = waypoint_positions['refrigerator']
    kitchen_pos = waypoint_positions['kitchen']
    coffee_table_pos = waypoint_positions['coffee_table']
    living_room_pos = waypoint_positions['living_room']

    # Inter-room navigation: Start to Kitchen
    path_to_kitchen = solve_astar(env, start=start_pos, goal=kitchen_pos)

    # Intra-room navigation: Kitchen to Refrigerator
    path_to_refrigerator = solve_rrt(env, start=path_to_kitchen[-1], goal=refrigerator_pos)

    # Inter-room navigation: Kitchen to Living Room
    path_to_living_room = solve_astar(env, start=kitchen_pos, goal=living_room_pos)

    # Intra-room navigation: Living Room to Coffee Table
    path_to_coffee_table = solve_rrt(env, start=path_to_living_room[-1], goal=coffee_table_pos)

    # Combine paths
    full_path = np.vstack([
        path_to_kitchen,
        path_to_refrigerator[1:],  # Remove duplicate connection point
        path_to_living_room[1:],   # Remove duplicate connection point
        path_to_coffee_table[1:]   # Remove duplicate connection point
    ])

    return full_path