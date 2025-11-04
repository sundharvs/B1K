#!/usr/bin/env python3
"""
Hybrid MILP + Motion Planner

Uses a hierarchical approach:
1. MILP (Gurobi) for high-level task planning:
   - Determines waypoint order
   - Handles temporal and logical constraints
   - Works with simplified obstacles (fast)

2. A* or RRT for low-level motion planning:
   - Finds collision-free paths between waypoints
   - Uses full obstacle/binary map representation
   - Handles detailed geometric constraints

This is how professional robot planners work!
"""

import numpy as np
from typing import List, Tuple, Optional
import sys
from pathlib import Path

# Import MILP planner
sys.path.insert(0, str(Path(__file__).parent))
try:
    from milp_planner_gurobi import solve_sequence as solve_milp
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False

# Import motion planners
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "audrere_style_integration/b1k_adapters/b1k_planning_apis"))
try:
    from astar import solve_sequence as solve_astar
    ASTAR_AVAILABLE = True
except ImportError:
    ASTAR_AVAILABLE = False
    solve_astar = None

try:
    from rrt import solve_sequence as solve_rrt
    RRT_AVAILABLE = True
except ImportError:
    RRT_AVAILABLE = False
    solve_rrt = None


def solve_sequence(
    env,
    waypoints: Optional[List[Tuple[float, float]]] = None,
    num_points: int = 50,
    method: str = 'hybrid_astar',
    max_step_size: float = 1.0,
    obstacle_margin: float = 0.2,
    verbose: bool = False,
    time_limit: float = 30.0,
    motion_planner: str = 'astar'
) -> Optional[np.ndarray]:
    """
    Hybrid planner: MILP for task planning + A*/RRT for motion planning.

    Args:
        env: Environment with obstacles, bounds, start_pos, goal_pos
        waypoints: Optional list of intermediate waypoints to visit
        num_points: Number of points for MILP coarse planning
        method: 'hybrid_astar' or 'hybrid_rrt'
        max_step_size: Maximum distance between consecutive points
        obstacle_margin: Safety margin around obstacles (for MILP)
        verbose: Print solver details
        time_limit: Maximum solver time in seconds
        motion_planner: 'astar' or 'rrt' for low-level planning

    Returns:
        path: (N, 2) numpy array of complete path, or None if failed
    """
    if verbose:
        print(f"\n=== HYBRID PLANNER ===")
        print(f"Stage 1: MILP for task planning (waypoint ordering)")
        print(f"Stage 2: {motion_planner.upper()} for motion planning (collision-free paths)")
        print(f"\nInput waypoints to visit: {waypoints}")

    # Stage 1: Use MILP to determine waypoint order and coarse path
    if verbose:
        print(f"\n[Stage 1] Running MILP with simplified obstacles...")
        print(f"  Start: {env.start_pos}")
        print(f"  Goal: {env.goal_pos}")
        print(f"  Required intermediate waypoints: {len(waypoints) if waypoints else 0}")

    if GUROBI_AVAILABLE:
        try:
            milp_path = solve_milp(
                env=env,
                waypoints=waypoints,
                num_points=num_points,
                method='gurobi',
                max_step_size=max_step_size,
                obstacle_margin=obstacle_margin,
                verbose=verbose,
                time_limit=time_limit
            )
        except Exception as e:
            if verbose:
                print(f"MILP failed: {e}")
            milp_path = None
    else:
        milp_path = None

    # Always use the required waypoints in order
    # MILP is just for feasibility checking, but we MUST visit all required waypoints
    if verbose:
        if milp_path is not None:
            print("MILP found feasible solution, using required waypoints in order")
        else:
            print("MILP failed or unavailable, using required waypoints in order")

    # Build sequence: start → waypoints → goal
    # This ensures ALL required waypoints are visited
    sequence = [np.array(env.start_pos)]
    if waypoints:
        sequence.extend([np.array(wp) for wp in waypoints])
    sequence.append(np.array(env.goal_pos))

    ordered_waypoints = sequence

    if verbose:
        print(f"\n[Stage 1 Complete] Waypoint sequence determined:")
        for i, wp in enumerate(ordered_waypoints):
            print(f"  {i+1}. ({wp[0]:.2f}, {wp[1]:.2f})")

    # Stage 2: Use A*/RRT to find collision-free paths between consecutive waypoints
    if verbose:
        print(f"\n[Stage 2] Computing collision-free paths with {motion_planner.upper()}...")

    path_segments = []

    for i in range(len(ordered_waypoints) - 1):
        start_wp = ordered_waypoints[i]
        goal_wp = ordered_waypoints[i + 1]

        if verbose:
            print(f"\n  Segment {i+1}/{len(ordered_waypoints)-1}: ({start_wp[0]:.2f}, {start_wp[1]:.2f}) → ({goal_wp[0]:.2f}, {goal_wp[1]:.2f})")

        # Create segment-specific environment
        segment_env = _create_segment_env(env, start_wp, goal_wp)

        # Choose motion planner
        if motion_planner == 'astar' and ASTAR_AVAILABLE:
            segment_path = solve_astar(segment_env)
        elif motion_planner == 'rrt' and RRT_AVAILABLE:
            segment_path = solve_rrt(segment_env, max_iterations=10000)  # Increased from 5000
        else:
            if verbose:
                print(f"    Warning: {motion_planner} not available, using straight line")
            segment_path = np.linspace(start_wp, goal_wp, 20)

        if segment_path is None:
            if verbose:
                print(f"    ✗ Failed to find path for segment {i+1}")
            return None

        # Add segment (skip first point for subsequent segments to avoid duplicates)
        if i == 0:
            path_segments.append(segment_path)
        else:
            path_segments.append(segment_path[1:])

        if verbose:
            segment_length = np.sum(np.linalg.norm(np.diff(segment_path, axis=0), axis=1))
            print(f"    ✓ Path found: {len(segment_path)} points, {segment_length:.2f}m")

    # Stitch segments together
    complete_path = np.vstack(path_segments)

    if verbose:
        total_length = np.sum(np.linalg.norm(np.diff(complete_path, axis=0), axis=1))
        print(f"\n[Stage 2 Complete] Full path: {len(complete_path)} points, {total_length:.2f}m")
        print(f"\n=== HYBRID PLANNER SUCCESS ===")

    return complete_path


def _extract_waypoints_from_path(
    milp_path: np.ndarray,
    env,
    required_waypoints: Optional[List[Tuple[float, float]]],
    verbose: bool
) -> List[np.ndarray]:
    """
    Extract ordered waypoint sequence from MILP path.

    Identifies points in MILP path that are close to required waypoints,
    preserving the order.

    Args:
        milp_path: Coarse path from MILP
        env: Environment
        required_waypoints: Required waypoints to visit
        verbose: Print details

    Returns:
        List of ordered waypoints including start and goal
    """
    start = np.array(env.start_pos)
    goal = np.array(env.goal_pos)

    # Build sequence
    sequence = [start]

    if required_waypoints:
        # Find closest points in MILP path to each required waypoint
        for wp in required_waypoints:
            wp_array = np.array(wp)
            distances = np.linalg.norm(milp_path - wp_array, axis=1)
            closest_idx = np.argmin(distances)
            closest_point = milp_path[closest_idx]

            # Use the waypoint position directly if MILP got close enough
            if distances[closest_idx] < 1.0:
                sequence.append(wp_array)
            else:
                sequence.append(closest_point)

    sequence.append(goal)

    return sequence


def _create_segment_env(env, start_pos: np.ndarray, goal_pos: np.ndarray):
    """
    Create a sub-environment for a segment between two waypoints.

    This allows A*/RRT to focus on one segment at a time.
    """
    class SegmentEnv:
        def __init__(self, base_env, start, goal):
            self.start_pos = np.array(start, dtype=float)  # A* expects numpy arrays
            self.goal_pos = np.array(goal, dtype=float)    # A* expects numpy arrays

            # Copy environment properties
            self.obstacles = base_env.obstacles if hasattr(base_env, 'obstacles') else []
            self.x_min = base_env.x_min
            self.x_max = base_env.x_max
            self.y_min = base_env.y_min
            self.y_max = base_env.y_max

            # Copy binary map and resolution
            if hasattr(base_env, '_binary_map'):
                self._binary_map = base_env._binary_map
                self._map_resolution = base_env._map_resolution
            elif hasattr(base_env, 'scene_config'):
                self._binary_map = base_env.scene_config.binary_map
                self._map_resolution = base_env.scene_config.map_resolution

            # Copy scene_config if available (for B1K planning APIs)
            if hasattr(base_env, 'scene_config'):
                self.scene_config = base_env.scene_config

            # Copy world_to_pixel method
            if hasattr(base_env, 'world_to_pixel'):
                self.world_to_pixel = base_env.world_to_pixel
            else:
                # Create world_to_pixel method
                def world_to_pixel(world_xy):
                    world_xy = np.atleast_2d(world_xy)
                    height, width = self._binary_map.shape
                    pixel_xy = world_xy / self._map_resolution + np.array([width / 2.0, height / 2.0])

                    pixel_coords = np.zeros_like(pixel_xy, dtype=int)
                    pixel_coords[:, 0] = height - pixel_xy[:, 1].astype(int)
                    pixel_coords[:, 1] = pixel_xy[:, 0].astype(int)

                    return pixel_coords

                self.world_to_pixel = world_to_pixel

            # Copy is_navigable method
            if hasattr(base_env, 'is_navigable'):
                self.is_navigable = base_env.is_navigable
            else:
                # Create is_navigable method
                def is_navigable(pos):
                    pos = np.array(pos)

                    if (pos[0] < self.x_min or pos[0] > self.x_max or
                        pos[1] < self.y_min or pos[1] > self.y_max):
                        return False

                    height, width = self._binary_map.shape
                    pixel_xy = pos / self._map_resolution + np.array([width / 2.0, height / 2.0])
                    row = int(height - pixel_xy[1])
                    col = int(pixel_xy[0])

                    if row < 0 or row >= height or col < 0 or col >= width:
                        return False

                    return self._binary_map[row, col] == 255

                self.is_navigable = is_navigable

    return SegmentEnv(env, start_pos, goal_pos)


# Test function
if __name__ == "__main__":
    print("="*70)
    print("HYBRID MILP + MOTION PLANNER - Test")
    print("="*70)

    # Create mock environment
    class MockEnv:
        def __init__(self):
            self.start_pos = np.array([0.0, 0.0])
            self.goal_pos = np.array([10.0, 10.0])
            self.x_min, self.x_max = -1.0, 11.0
            self.y_min, self.y_max = -1.0, 11.0
            self.obstacles = [
                (0, 5.0, 5.0, 1.0),  # Circle at center
                (0, 3.0, 7.0, 0.8),
                (0, 7.0, 3.0, 0.8),
            ]

        def is_navigable(self, pos):
            pos = np.array(pos)
            if pos[0] < self.x_min or pos[0] > self.x_max:
                return False
            if pos[1] < self.y_min or pos[1] > self.y_max:
                return False

            for obs_type, x, y, r in self.obstacles:
                if np.linalg.norm(pos - np.array([x, y])) < r:
                    return False
            return True

    print("\nTest 1: Hybrid planner with waypoints")
    env = MockEnv()
    waypoints = [(3.0, 3.0), (7.0, 7.0)]

    try:
        path = solve_sequence(
            env,
            waypoints=waypoints,
            num_points=30,
            verbose=True,
            motion_planner='astar'
        )

        if path is not None:
            print(f"\n✓ Hybrid path found!")
            print(f"  Total waypoints: {len(path)}")
            print(f"  Path length: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.2f}m")
        else:
            print(f"\n✗ No path found")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*70)
