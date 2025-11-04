#!/usr/bin/env python3
"""
Unified Task Interface for BDDL NL Integration

Connects all components:
- BDDL NL task parser
- Semantic location mapper
- Multi-waypoint environment
- All planning algorithms (A*, RRT, RRT*, PRM, MILP, Potential Fields)

Provides a single, simple interface for solving BDDL NL tasks.
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt

# Add paths for imports
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "audrere_style_integration/b1k_adapters"))

# Import components
from bddl_nl_task_parser import parse_bddl_nl_task, NavigationTask
from semantic_location_mapper import SemanticLocationMapper, SemanticLocation
from multi_waypoint_env import MultiWaypointPlanningEnv

try:
    from b1k_scene_config import load_b1k_scene
    from b1k_planning_apis.astar import solve_sequence as solve_astar
    from b1k_planning_apis.rrt import solve_sequence as solve_rrt
except ImportError:
    print("Warning: Could not import B1K adapters")
    load_b1k_scene = None
    solve_astar = None
    solve_rrt = None

# Import new planners
sys.path.insert(0, str(Path(__file__).parent / "planning_apis"))
try:
    from rrt_star import solve_sequence as solve_rrt_star
    from prm import solve_sequence as solve_prm
    from potential_fields import solve_sequence as solve_potential_fields
    from milp_planner import solve_sequence as solve_milp
    from hybrid_milp_motion_planner import solve_sequence as solve_hybrid
except ImportError as e:
    print(f"Warning: Could not import new planners: {e}")
    solve_rrt_star = None
    solve_prm = None
    solve_potential_fields = None
    solve_milp = None
    solve_hybrid = None


@dataclass
class PlanningResult:
    """Result of planning task"""
    success: bool
    path: Optional[np.ndarray]
    planner_name: str
    path_length: float
    num_waypoints: int
    execution_time: float
    evaluation: Dict[str, Any]
    error_message: Optional[str] = None


class UnifiedTaskSolver:
    """
    Unified interface for solving BDDL NL navigation tasks.

    Workflow:
    1. Parse BDDL NL task description
    2. Map semantic locations to coordinates
    3. Create multi-waypoint environment
    4. Solve with selected planner(s)
    5. Evaluate and return results
    """

    AVAILABLE_PLANNERS = {
        'astar': solve_astar,
        'rrt': solve_rrt,
        'rrt_star': solve_rrt_star,
        'prm': solve_prm,
        'milp': solve_milp,
        'potential_fields': solve_potential_fields,
        'hybrid': solve_hybrid,  # Hybrid MILP + A*/RRT planner
    }

    def __init__(
        self,
        scene_dir: str,
        task_json_path: Optional[str] = None,
        task_data: Optional[NavigationTask] = None,
        verbose: bool = True
    ):
        """
        Initialize unified task solver.

        Args:
            scene_dir: Path to B1K scene directory
            task_json_path: Path to BDDL NL task JSON
            task_data: Optional pre-parsed NavigationTask
            verbose: Print progress messages
        """
        self.scene_dir = scene_dir
        self.task_json_path = task_json_path
        self.verbose = verbose

        # Parse task
        if task_data:
            self.task = task_data
        elif task_json_path:
            self.task = parse_bddl_nl_task(task_json_path)
        else:
            raise ValueError("Must provide either task_json_path or task_data")

        # Load scene configuration (needed for navigability checks)
        if self.verbose:
            print(f"Loading scene: {scene_dir}")
        self.scene_config = load_b1k_scene(scene_dir)

        # Create semantic location mapper
        self.mapper = SemanticLocationMapper(scene_dir)

        # Resolve waypoint locations (requires scene_config for navigability)
        if self.verbose:
            print(f"Resolving {len(self.task.waypoints)} waypoints...")
        self.waypoint_positions = self._resolve_waypoints()

        # Connectivity pre-check (fail fast if waypoints are disconnected)
        if self.verbose:
            print(f"\nChecking waypoint connectivity...")
        is_connected, connectivity_msg = self.check_waypoint_connectivity(self.waypoint_positions)

        if not is_connected:
            if self.verbose:
                print(f"  ✗ {connectivity_msg}")
            raise ValueError(f"Connectivity check failed: {connectivity_msg}")
        else:
            if self.verbose:
                print(f"  ✓ {connectivity_msg}")

        # Create environment
        self.env = None  # Created when needed

    def _find_closest_navigable_position(
        self,
        target_pos: Tuple[float, float],
        search_radius: float = 3.0,  # Increased from 2.0 to 3.0
        num_samples: int = 48  # Increased from 32 to 48 for better coverage
    ) -> Optional[Tuple[float, float]]:
        """
        Find the closest navigable position to a target location.

        This is crucial for objects that are themselves obstacles (e.g., furniture).
        We search in a circular pattern around the target to find the nearest free space.

        Args:
            target_pos: Target (x, y) position (possibly in obstacle)
            search_radius: Maximum search radius in meters
            num_samples: Number of angular samples around the circle

        Returns:
            Closest navigable (x, y) position, or None if none found
        """
        target = np.array(target_pos)

        # Check if target itself is navigable (room center, etc.)
        # We need a temporary way to check navigability
        # Use the scene_config's binary map
        binary_map = self.scene_config.binary_map
        map_resolution = self.scene_config.map_resolution

        def is_navigable(pos):
            """Check if position is navigable using binary map"""
            pos = np.array(pos)

            # Check bounds
            if (pos[0] < self.scene_config.x_min or pos[0] > self.scene_config.x_max or
                pos[1] < self.scene_config.y_min or pos[1] > self.scene_config.y_max):
                return False

            # Convert to pixel coordinates
            height, width = binary_map.shape
            pixel_xy = pos / map_resolution + np.array([width / 2.0, height / 2.0])
            row = int(height - pixel_xy[1])
            col = int(pixel_xy[0])

            if row < 0 or row >= height or col < 0 or col >= width:
                return False

            return binary_map[row, col] == 255

        # Check if target is already navigable
        if is_navigable(target_pos):
            return target_pos

        # Search in expanding circles
        best_pos = None
        min_dist = float('inf')

        for r in np.linspace(0.3, search_radius, 8):  # Try increasing radii
            angles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)

            for angle in angles:
                candidate = target + r * np.array([np.cos(angle), np.sin(angle)])
                candidate_tuple = (candidate[0], candidate[1])

                if is_navigable(candidate_tuple):
                    dist = np.linalg.norm(candidate - target)
                    if dist < min_dist:
                        min_dist = dist
                        best_pos = candidate_tuple

            # If we found a valid position, return it
            if best_pos is not None:
                return best_pos

        return best_pos

    def _resolve_waypoints(self) -> List[Tuple[float, float]]:
        """
        Resolve semantic waypoint names to navigable coordinates with ROBUST error handling.

        NEW DESIGN PHILOSOPHY:
        - NEVER skip waypoints without exhaustive resolution attempts
        - NEVER allow trivial solutions (start == goal)
        - FAIL FAST with informative errors rather than silently degrading

        Resolution Strategy per waypoint:
        1. Try mapper.get_location (multi-level resolution)
        2. If object not found, try find ANY object in scene as proxy
        3. If room not found and is critical, try scene centroid with WARNING
        4. If navigable position not found, expand search radius aggressively
        5. Only after ALL attempts, raise clear error (never skip silently)

        Returns:
            List of (x, y) positions

        Raises:
            ValueError: If waypoints cannot be resolved or would create invalid task
        """
        positions = []
        resolution_warnings = []
        resolution_details = []

        for i, wp in enumerate(self.task.waypoints):
            wp_name = wp.name

            if self.verbose:
                print(f"\n  Resolving waypoint {i+1}/{len(self.task.waypoints)}: '{wp_name}'")

            # LEVEL 1: Try standard resolution (already multi-level in mapper)
            loc = self.mapper.get_location(wp_name)

            # LEVEL 2: If complete failure, try more aggressive fallbacks
            if loc is None:
                if self.verbose:
                    print(f"    ⚠ Initial resolution failed, trying aggressive fallbacks...")

                # For truly unresolvable objects (mailbox, outdoor items in indoor scene)
                # Try to find a semantically similar proxy object
                proxy_obj = self._find_proxy_object(wp_name)

                if proxy_obj:
                    loc = SemanticLocation(
                        name=f"{wp_name}_proxy_{proxy_obj.name}",
                        location_type='object',
                        position_2d=proxy_obj.position_2d,
                        confidence=0.3,  # Low confidence - it's a proxy!
                        metadata={'proxy_for': wp_name, 'actual_object': proxy_obj.name, 'warning': 'Using proxy object'}
                    )
                    resolution_warnings.append(f"'{wp_name}' not found, using proxy object '{proxy_obj.name}'")
                    if self.verbose:
                        print(f"    ⚠ Using proxy object '{proxy_obj.name}' for unresolvable '{wp_name}'")

            # LEVEL 3: If still None and it's a critical waypoint, fail with informative error
            if loc is None:
                error_msg = (
                    f"Cannot resolve waypoint '{wp_name}' (position {i+1}/{len(self.task.waypoints)}). "
                    f"This object/location does not exist in the scene and no suitable proxy was found. "
                    f"This task may be incompatible with the current scene."
                )
                if self.verbose:
                    print(f"    ✗ {error_msg}")
                raise ValueError(error_msg)

            # Now we have a location (either real or proxy)
            semantic_pos = (float(loc.position_2d[0]), float(loc.position_2d[1]))

            # For objects (or proxies), find closest navigable position
            if loc.location_type == 'object':
                # Try with standard search radius first
                navigable_pos = self._find_closest_navigable_position(semantic_pos, search_radius=3.0)

                # If failed, try MUCH larger search radius (aggressive)
                if navigable_pos is None:
                    if self.verbose:
                        print(f"    ⚠ Standard search failed, expanding to 10m radius...")
                    navigable_pos = self._find_closest_navigable_position(semantic_pos, search_radius=10.0, num_samples=72)

                # If STILL failed, this object is in a truly inaccessible location
                if navigable_pos is None:
                    error_msg = (
                        f"Waypoint '{wp_name}' at position {semantic_pos} has no navigable approach position "
                        f"within 10m radius. This object may be completely surrounded by obstacles or outside "
                        f"the navigable area. Task cannot be completed."
                    )
                    if self.verbose:
                        print(f"    ✗ {error_msg}")
                    raise ValueError(error_msg)

                positions.append(navigable_pos)
                dist = np.linalg.norm(np.array(navigable_pos) - np.array(semantic_pos))

                resolution_details.append({
                    'waypoint': wp_name,
                    'type': loc.location_type,
                    'position': navigable_pos,
                    'distance_from_target': dist,
                    'confidence': loc.confidence
                })

                if self.verbose:
                    conf_note = f" [confidence: {loc.confidence:.2f}]" if loc.confidence < 1.0 else ""
                    proxy_note = f" [PROXY for {loc.metadata.get('proxy_for')}]" if loc.metadata and 'proxy_for' in loc.metadata else ""
                    print(f"    ✓ {wp_name} → ({navigable_pos[0]:.2f}, {navigable_pos[1]:.2f}) [approach, {dist:.2f}m from object]{conf_note}{proxy_note}")

            else:  # Room or region
                # For rooms, check navigability and use as-is or find navigable nearby
                if self._is_position_navigable(semantic_pos):
                    navigable_pos = semantic_pos
                else:
                    # Room centroid might be in obstacle, find nearby navigable position
                    if self.verbose:
                        print(f"    ⚠ Room centroid not navigable, finding nearby position...")
                    navigable_pos = self._find_closest_navigable_position(semantic_pos, search_radius=5.0)

                    if navigable_pos is None:
                        error_msg = (
                            f"Room '{wp_name}' centroid at {semantic_pos} is not navigable and no "
                            f"navigable position found within 5m. Room may not exist or be inaccessible."
                        )
                        if self.verbose:
                            print(f"    ✗ {error_msg}")
                        raise ValueError(error_msg)

                positions.append(navigable_pos)

                resolution_details.append({
                    'waypoint': wp_name,
                    'type': loc.location_type,
                    'position': navigable_pos,
                    'confidence': loc.confidence
                })

                if self.verbose:
                    conf_note = f" [confidence: {loc.confidence:.2f}]" if loc.confidence < 1.0 else ""
                    inferred_note = " [inferred]" if loc.metadata and loc.metadata.get('inferred') else ""
                    print(f"    ✓ {wp_name} → ({navigable_pos[0]:.2f}, {navigable_pos[1]:.2f}){conf_note}{inferred_note}")

        # SEMANTIC VALIDATION - Critical checks before returning
        if len(positions) < 2:
            raise ValueError(
                f"Need at least 2 waypoints for navigation task, but only resolved {len(positions)} waypoints. "
                f"Original task had {len(self.task.waypoints)} waypoints. Task cannot be completed."
            )

        # Check for degenerate case: start == goal
        start_pos = np.array(positions[0])
        goal_pos = np.array(positions[-1])
        distance = np.linalg.norm(goal_pos - start_pos)

        if distance < 0.5:  # Less than 50cm apart
            error_msg = (
                f"DEGENERATE TASK: Start and goal positions are identical or nearly identical "
                f"(distance: {distance:.2f}m). Start: {positions[0]}, Goal: {positions[-1]}. "
                f"This creates a trivial/meaningless navigation task. Task cannot be completed."
            )
            if self.verbose:
                print(f"\n  ✗ {error_msg}")
            raise ValueError(error_msg)

        # Print warnings if any
        if resolution_warnings:
            print(f"\n  ⚠ RESOLUTION WARNINGS:")
            for warning in resolution_warnings:
                print(f"    - {warning}")

        if self.verbose:
            print(f"\n  ✓ Successfully resolved {len(positions)} waypoints")
            print(f"    Start → Goal distance: {distance:.2f}m")

        return positions

    def _find_proxy_object(self, semantic_name: str) -> Optional[Any]:
        """
        Find a proxy object when the requested object doesn't exist.

        Strategy: Look for any object in the scene that could serve as a proxy.
        For example, if "mailbox" doesn't exist, try "box" or any container.

        Args:
            semantic_name: The semantic name that failed to resolve

        Returns:
            ObjectInfo if a suitable proxy found, None otherwise
        """
        # Get all objects in scene
        all_objects = self.scene_data.objects if hasattr(self, 'scene_data') else self.mapper.scene_data.objects

        if not all_objects:
            return None

        # Strategy: Return a random well-positioned object as last resort
        # This is better than failing completely for truly scene-inappropriate tasks
        # Prioritize furniture items (more likely to be accessible)
        furniture_keywords = ['table', 'chair', 'sofa', 'desk', 'shelf', 'counter', 'cabinet']

        for obj in all_objects:
            if obj.category and any(kw in obj.category.lower() for kw in furniture_keywords):
                return obj

        # If no furniture, return first object
        if all_objects:
            return all_objects[0]

        return None

    def _is_position_navigable(self, pos: Tuple[float, float]) -> bool:
        """
        Check if a position is navigable using the scene's binary map.

        Args:
            pos: (x, y) position to check

        Returns:
            True if navigable, False otherwise
        """
        binary_map = self.scene_config.binary_map
        map_resolution = self.scene_config.map_resolution

        pos = np.array(pos)

        # Check bounds
        if (pos[0] < self.scene_config.x_min or pos[0] > self.scene_config.x_max or
            pos[1] < self.scene_config.y_min or pos[1] > self.scene_config.y_max):
            return False

        # Convert to pixel coordinates
        height, width = binary_map.shape
        pixel_xy = pos / map_resolution + np.array([width / 2.0, height / 2.0])
        row = int(height - pixel_xy[1])
        col = int(pixel_xy[0])

        if row < 0 or row >= height or col < 0 or col >= width:
            return False

        return binary_map[row, col] == 255

    def check_waypoint_connectivity(self, positions: List[Tuple[float, float]]) -> Tuple[bool, str]:
        """
        Check if all waypoints are in connected navigable regions using BFS.

        This is a critical pre-flight check to catch disconnected waypoints early
        before wasting time on planning that will definitely fail.

        Args:
            positions: List of (x, y) waypoint positions

        Returns:
            (is_connected, diagnostic_message)
        """
        if len(positions) < 2:
            return True, "Only one waypoint, connectivity check not needed"

        binary_map = self.scene_config.binary_map
        map_resolution = self.scene_config.map_resolution
        height, width = binary_map.shape

        def world_to_pixel(pos):
            """Convert world coordinates to pixel coordinates"""
            pixel_xy = np.array(pos) / map_resolution + np.array([width / 2.0, height / 2.0])
            row = int(height - pixel_xy[1])
            col = int(pixel_xy[0])
            return row, col

        # Convert all positions to pixel coordinates
        pixel_positions = [world_to_pixel(pos) for pos in positions]

        # Check each consecutive pair
        from collections import deque

        for i in range(len(pixel_positions) - 1):
            start_row, start_col = pixel_positions[i]
            goal_row, goal_col = pixel_positions[i + 1]

            # Quick BFS to check connectivity (limit to avoid long computation)
            visited = set()
            queue = deque([(start_row, start_col)])
            visited.add((start_row, start_col))
            found = False
            max_iterations = 50000  # Limit search

            iterations = 0
            while queue and iterations < max_iterations:
                iterations += 1
                row, col = queue.popleft()

                # Check if we reached goal
                if abs(row - goal_row) <= 2 and abs(col - goal_col) <= 2:
                    found = True
                    break

                # Explore neighbors (8-connected)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                    new_row, new_col = row + dr, col + dc

                    if (0 <= new_row < height and 0 <= new_col < width and
                        (new_row, new_col) not in visited and
                        binary_map[new_row, new_col] == 255):
                        visited.add((new_row, new_col))
                        queue.append((new_row, new_col))

            if not found:
                return False, (
                    f"Waypoints {i} and {i+1} are in DISCONNECTED navigable regions. "
                    f"No path exists between {positions[i]} and {positions[i+1]}. "
                    f"This task cannot be completed in this scene."
                )

        return True, "All waypoints are connected"

    def create_environment(
        self,
        start_pos: Optional[Tuple[float, float]] = None,
        goal_pos: Optional[Tuple[float, float]] = None
    ) -> MultiWaypointPlanningEnv:
        """
        Create multi-waypoint planning environment.

        Args:
            start_pos: Optional start position (default: first waypoint)
            goal_pos: Optional goal position (default: last waypoint)

        Returns:
            MultiWaypointPlanningEnv
        """
        if len(self.waypoint_positions) < 2:
            raise ValueError("Need at least 2 waypoints to create environment")

        # Use waypoints as start/goal if not provided
        if start_pos is None:
            start_pos = self.waypoint_positions[0]
        if goal_pos is None:
            goal_pos = self.waypoint_positions[-1]

        # Intermediate waypoints
        intermediate = self.waypoint_positions[1:-1] if len(self.waypoint_positions) > 2 else []

        # Get waypoint names
        waypoint_names = [wp.name for wp in self.task.waypoints[1:-1]] if len(self.task.waypoints) > 2 else []

        # Create environment
        env = MultiWaypointPlanningEnv(
            scene_config=self.scene_config,
            start_pos=start_pos,
            waypoints=intermediate,
            goal_pos=goal_pos,
            waypoint_names=waypoint_names,
            ordered=True
        )

        return env

    def solve(
        self,
        planner: str = 'astar',
        **planner_kwargs
    ) -> PlanningResult:
        """
        Solve task with specified planner.

        Args:
            planner: Planner name ('astar', 'rrt', 'rrt_star', 'prm', 'milp', 'potential_fields')
            **planner_kwargs: Additional arguments for planner

        Returns:
            PlanningResult
        """
        import time

        if planner not in self.AVAILABLE_PLANNERS:
            return PlanningResult(
                success=False,
                path=None,
                planner_name=planner,
                path_length=0.0,
                num_waypoints=0,
                execution_time=0.0,
                evaluation={},
                error_message=f"Unknown planner: {planner}"
            )

        solve_fn = self.AVAILABLE_PLANNERS[planner]

        if solve_fn is None:
            return PlanningResult(
                success=False,
                path=None,
                planner_name=planner,
                path_length=0.0,
                num_waypoints=0,
                execution_time=0.0,
                evaluation={},
                error_message=f"Planner '{planner}' not available (import failed)"
            )

        # Create environment if not exists
        if self.env is None:
            self.env = self.create_environment()

        # Solve
        if self.verbose:
            print(f"\nSolving with {planner}...")

        start_time = time.time()

        try:
            # Get intermediate waypoints (exclude start and goal)
            intermediate = self.env.waypoints

            # Call planner
            path = solve_fn(self.env, waypoints=intermediate, **planner_kwargs)

            execution_time = time.time() - start_time

            if path is None:
                return PlanningResult(
                    success=False,
                    path=None,
                    planner_name=planner,
                    path_length=0.0,
                    num_waypoints=0,
                    execution_time=execution_time,
                    evaluation={},
                    error_message="Planner returned None (no path found)"
                )

            # Evaluate path
            evaluation = self.env.evaluate(path)

            path_length = self.env.compute_path_length(path) if path is not None else 0.0

            if self.verbose:
                if evaluation['success']:
                    print(f"  ✓ Success! Path length: {path_length:.2f}m")
                else:
                    print(f"  ✗ Failed: {evaluation['diagnose']}")

            return PlanningResult(
                success=evaluation['success'],
                path=path,
                planner_name=planner,
                path_length=path_length,
                num_waypoints=len(path) if path is not None else 0,
                execution_time=execution_time,
                evaluation=evaluation,
                error_message=None if evaluation['success'] else evaluation['diagnose']
            )

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"Exception during planning: {str(e)}"

            if self.verbose:
                print(f"  ✗ Error: {error_msg}")

            return PlanningResult(
                success=False,
                path=None,
                planner_name=planner,
                path_length=0.0,
                num_waypoints=0,
                execution_time=execution_time,
                evaluation={},
                error_message=error_msg
            )

    def solve_all(self, planners: Optional[List[str]] = None, **planner_kwargs) -> Dict[str, PlanningResult]:
        """
        Solve task with multiple planners.

        Args:
            planners: List of planner names (default: all available)
            **planner_kwargs: Arguments passed to all planners

        Returns:
            Dictionary mapping planner name → PlanningResult
        """
        if planners is None:
            planners = list(self.AVAILABLE_PLANNERS.keys())

        results = {}

        for planner_name in planners:
            result = self.solve(planner_name, **planner_kwargs)
            results[planner_name] = result

        return results

    def visualize(self, result: PlanningResult, output_path: Optional[str] = None):
        """
        Visualize planning result.

        Args:
            result: PlanningResult to visualize
            output_path: Optional output file path
        """
        if self.env is None:
            self.env = self.create_environment()

        plt.figure(figsize=(12, 10))
        self.env.visualization(result.path)

        title = f"{self.task.task_name} - {result.planner_name}"
        if result.success:
            title += f" ✓ ({result.path_length:.1f}m, {result.num_waypoints} waypoints)"
        else:
            title += " ✗ FAILED"

        plt.title(title)

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            if self.verbose:
                print(f"Visualization saved to: {output_path}")
        else:
            plt.show()

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of task and environment"""
        return {
            'task_name': self.task.task_name,
            'task_description': self.task.description,
            'num_waypoints': len(self.task.waypoints),
            'waypoint_names': [wp.name for wp in self.task.waypoints],
            'resolved_positions': len(self.waypoint_positions),
            'scene': self.scene_dir,
            'available_planners': list(self.AVAILABLE_PLANNERS.keys()),
        }


# Convenience functions
def solve_bddl_task(
    scene_dir: str,
    task_json_path: str,
    planner: str = 'astar',
    verbose: bool = True,
    **kwargs
) -> PlanningResult:
    """
    Solve a BDDL NL task (convenience function).

    Args:
        scene_dir: Path to B1K scene directory
        task_json_path: Path to BDDL NL task JSON
        planner: Planner to use
        verbose: Print progress
        **kwargs: Additional planner arguments

    Returns:
        PlanningResult
    """
    solver = UnifiedTaskSolver(scene_dir, task_json_path, verbose=verbose)
    return solver.solve(planner, **kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Unified BDDL NL Task Solver")
    parser.add_argument(
        "scene_dir",
        type=str,
        help="Path to B1K scene directory"
    )
    parser.add_argument(
        "task_json",
        type=str,
        help="Path to BDDL NL task JSON"
    )
    parser.add_argument(
        "--planner",
        type=str,
        default="astar",
        choices=['astar', 'rrt', 'rrt_star', 'prm', 'milp', 'potential_fields', 'all'],
        help="Planner to use (or 'all' for comparison)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output visualization path"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("UNIFIED BDDL NL TASK SOLVER")
    print("=" * 70)

    # Create solver
    solver = UnifiedTaskSolver(args.scene_dir, args.task_json, verbose=True)

    # Print summary
    print("\n" + "=" * 70)
    print("TASK SUMMARY")
    print("=" * 70)
    summary = solver.get_summary()
    print(f"Task: {summary['task_name']}")
    print(f"Description: {summary['task_description']}")
    print(f"Waypoints: {summary['num_waypoints']}")
    print(f"Resolved: {summary['resolved_positions']}/{summary['num_waypoints']}")
    print(f"Available planners: {', '.join(summary['available_planners'])}")

    # Solve
    if args.planner == 'all':
        print("\n" + "=" * 70)
        print("SOLVING WITH ALL PLANNERS")
        print("=" * 70)

        results = solver.solve_all()

        # Print comparison
        print("\n" + "=" * 70)
        print("RESULTS COMPARISON")
        print("=" * 70)

        for planner_name, result in results.items():
            status = "✓" if result.success else "✗"
            print(f"{planner_name:15s} {status} {result.path_length:6.2f}m  "
                  f"{result.num_waypoints:4d} waypoints  {result.execution_time:.3f}s")

    else:
        result = solver.solve(args.planner)

        if result.success and args.output:
            solver.visualize(result, args.output)

    print("\n" + "=" * 70)
