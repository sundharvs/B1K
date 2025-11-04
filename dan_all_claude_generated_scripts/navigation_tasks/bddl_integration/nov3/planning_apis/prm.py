#!/usr/bin/env python3
"""
PRM (Probabilistic Roadmap) Path Planner

Multi-query sampling-based planning algorithm.
Builds a roadmap of free configurations during preprocessing,
then queries the roadmap for specific start/goal pairs.

Workflow:
1. Learning phase: Sample random configurations and build roadmap
2. Query phase: Connect start/goal to roadmap and find shortest path

Advantages:
- Efficient for multiple queries in same environment
- Good for complex environments
- Probabilistically complete
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Set
import heapq
from collections import defaultdict


class PRMRoadmap:
    """Probabilistic Roadmap data structure"""

    def __init__(self):
        self.nodes: List[np.ndarray] = []
        self.edges: Dict[int, Set[int]] = defaultdict(set)
        self.edge_costs: Dict[Tuple[int, int], float] = {}

    def add_node(self, position: np.ndarray) -> int:
        """Add node to roadmap, return node ID"""
        node_id = len(self.nodes)
        self.nodes.append(np.array(position, dtype=float))
        return node_id

    def add_edge(self, i: int, j: int, cost: float):
        """Add bidirectional edge between nodes i and j"""
        self.edges[i].add(j)
        self.edges[j].add(i)
        self.edge_costs[(i, j)] = cost
        self.edge_costs[(j, i)] = cost

    def get_neighbors(self, node_id: int) -> Set[int]:
        """Get neighbor node IDs"""
        return self.edges[node_id]

    def get_edge_cost(self, i: int, j: int) -> float:
        """Get edge cost between nodes i and j"""
        return self.edge_costs.get((i, j), float('inf'))

    def size(self) -> int:
        """Number of nodes in roadmap"""
        return len(self.nodes)


def build_roadmap(
    env: Any,
    num_samples: int = 1000,
    k_neighbors: int = 10,
    max_edge_length: float = 2.0
) -> PRMRoadmap:
    """
    Build PRM roadmap for environment.

    Args:
        env: Environment with is_navigable() and bounds
        num_samples: Number of samples to generate
        k_neighbors: Number of nearest neighbors to connect
        max_edge_length: Maximum edge length in meters

    Returns:
        PRMRoadmap
    """
    roadmap = PRMRoadmap()

    # Sample configurations
    samples = []
    attempts = 0
    max_attempts = num_samples * 10

    while len(samples) < num_samples and attempts < max_attempts:
        attempts += 1

        # Sample random position
        sample = np.array([
            np.random.uniform(env.x_min, env.x_max),
            np.random.uniform(env.y_min, env.y_max)
        ])

        # Check if valid
        if env.is_navigable(sample):
            node_id = roadmap.add_node(sample)
            samples.append((node_id, sample))

    # Connect neighbors
    for i, (node_i, pos_i) in enumerate(samples):
        # Find k nearest neighbors
        neighbors = find_k_nearest_neighbors(pos_i, samples, k_neighbors + 1)

        # Connect to neighbors (skip self)
        for neighbor_id, neighbor_pos in neighbors[1:]:
            distance = np.linalg.norm(pos_i - neighbor_pos)

            # Skip if too far
            if distance > max_edge_length:
                continue

            # Check if edge is collision-free
            if check_line_collision(env, pos_i, neighbor_pos):
                roadmap.add_edge(node_i, neighbor_id, distance)

    return roadmap


def find_k_nearest_neighbors(
    query: np.ndarray,
    samples: List[Tuple[int, np.ndarray]],
    k: int
) -> List[Tuple[int, np.ndarray]]:
    """
    Find k nearest neighbors to query point.

    Args:
        query: Query position
        samples: List of (node_id, position) tuples
        k: Number of neighbors

    Returns:
        List of k nearest (node_id, position) tuples
    """
    # Compute distances
    distances = [(node_id, pos, np.linalg.norm(query - pos)) for node_id, pos in samples]

    # Sort by distance
    distances.sort(key=lambda x: x[2])

    # Return k nearest
    return [(node_id, pos) for node_id, pos, _ in distances[:k]]


def check_line_collision(env: Any, p1: np.ndarray, p2: np.ndarray, resolution: float = 0.01) -> bool:
    """
    Check if line segment is collision-free.

    Args:
        env: Environment
        p1: Start point
        p2: End point
        resolution: Sampling resolution

    Returns:
        True if collision-free
    """
    distance = np.linalg.norm(p2 - p1)

    if distance < 1e-6:
        return env.is_navigable(p1)

    num_checks = int(np.ceil(distance / resolution))

    for i in range(num_checks + 1):
        t = i / num_checks if num_checks > 0 else 0
        point = (1 - t) * p1 + t * p2

        if not env.is_navigable(point):
            return False

    return True


def query_roadmap(
    roadmap: PRMRoadmap,
    env: Any,
    start: np.ndarray,
    goal: np.ndarray,
    k_connect: int = 5,
    max_connect_distance: float = 2.0
) -> Optional[List[int]]:
    """
    Query roadmap for path from start to goal.

    Args:
        roadmap: PRM roadmap
        env: Environment
        start: Start position
        goal: Goal position
        k_connect: Number of nodes to try connecting
        max_connect_distance: Maximum connection distance

    Returns:
        List of node IDs forming path, or None
    """
    # Add temporary start and goal nodes
    start_id = roadmap.add_node(start)
    goal_id = roadmap.add_node(goal)

    # Connect start to roadmap
    start_neighbors = find_k_nearest_neighbors(
        start,
        [(i, roadmap.nodes[i]) for i in range(start_id)],
        k_connect
    )

    for neighbor_id, neighbor_pos in start_neighbors:
        distance = np.linalg.norm(start - neighbor_pos)

        if distance <= max_connect_distance:
            if check_line_collision(env, start, neighbor_pos):
                roadmap.add_edge(start_id, neighbor_id, distance)

    # Connect goal to roadmap
    goal_neighbors = find_k_nearest_neighbors(
        goal,
        [(i, roadmap.nodes[i]) for i in range(goal_id)],
        k_connect
    )

    for neighbor_id, neighbor_pos in goal_neighbors:
        distance = np.linalg.norm(goal - neighbor_pos)

        if distance <= max_connect_distance:
            if check_line_collision(env, goal, neighbor_pos):
                roadmap.add_edge(goal_id, neighbor_id, distance)

    # Find shortest path using A*
    path = astar_roadmap(roadmap, start_id, goal_id)

    return path


def astar_roadmap(roadmap: PRMRoadmap, start_id: int, goal_id: int) -> Optional[List[int]]:
    """
    A* search on roadmap.

    Args:
        roadmap: PRM roadmap
        start_id: Start node ID
        goal_id: Goal node ID

    Returns:
        List of node IDs, or None if no path
    """
    if start_id >= roadmap.size() or goal_id >= roadmap.size():
        return None

    # Priority queue: (f_score, node_id)
    open_set = [(0.0, start_id)]
    came_from: Dict[int, int] = {}
    g_score: Dict[int, float] = {start_id: 0.0}

    goal_pos = roadmap.nodes[goal_id]

    while open_set:
        _, current = heapq.heappop(open_set)

        # Check if goal reached
        if current == goal_id:
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start_id)
            return path[::-1]

        # Explore neighbors
        for neighbor in roadmap.get_neighbors(current):
            tentative_g = g_score[current] + roadmap.get_edge_cost(current, neighbor)

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                # Heuristic: Euclidean distance to goal
                h = np.linalg.norm(roadmap.nodes[neighbor] - goal_pos)
                f = tentative_g + h

                heapq.heappush(open_set, (f, neighbor))

    return None


def prm_plan(
    env: Any,
    start: Optional[np.ndarray] = None,
    goal: Optional[np.ndarray] = None,
    roadmap: Optional[PRMRoadmap] = None,
    num_samples: int = 1000,
    k_neighbors: int = 10,
    max_edge_length: float = 2.0,
    k_connect: int = 5
) -> Optional[np.ndarray]:
    """
    Plan path using PRM.

    Args:
        env: Environment
        start: Start position (default: env.start_pos)
        goal: Goal position (default: env.goal_pos)
        roadmap: Optional pre-built roadmap (if None, builds new one)
        num_samples: Number of samples for roadmap
        k_neighbors: Number of neighbors to connect
        max_edge_length: Maximum edge length
        k_connect: Number of nodes to connect start/goal

    Returns:
        Path as (N, 2) array, or None
    """
    # Use env positions if not provided
    if start is None:
        start = env.start_pos
    if goal is None:
        goal = env.goal_pos

    start = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)

    # Build roadmap if not provided
    if roadmap is None:
        roadmap = build_roadmap(env, num_samples, k_neighbors, max_edge_length)

    # Query roadmap
    path_ids = query_roadmap(roadmap, env, start, goal, k_connect)

    if path_ids is None:
        return None

    # Convert node IDs to positions
    path = np.array([roadmap.nodes[node_id] for node_id in path_ids])

    return path


def solve_sequence(
    env: Any,
    waypoints: Optional[List[Tuple[float, float]]] = None,
    roadmap: Optional[PRMRoadmap] = None,
    **kwargs
) -> Optional[np.ndarray]:
    """
    Solve multi-waypoint sequence using PRM.

    Args:
        env: Environment
        waypoints: Optional intermediate waypoints
        roadmap: Optional pre-built roadmap
        **kwargs: Additional arguments for prm_plan()

    Returns:
        Complete path, or None
    """
    # Build roadmap once for all segments
    if roadmap is None:
        roadmap = build_roadmap(
            env,
            num_samples=kwargs.get('num_samples', 1000),
            k_neighbors=kwargs.get('k_neighbors', 10),
            max_edge_length=kwargs.get('max_edge_length', 2.0)
        )

    if waypoints is None or len(waypoints) == 0:
        # Single segment
        return prm_plan(env, roadmap=roadmap, **kwargs)

    # Multi-segment
    full_path = []
    sequence = [env.start_pos] + list(waypoints) + [env.goal_pos]

    for i in range(len(sequence) - 1):
        segment_start = np.array(sequence[i], dtype=float)
        segment_goal = np.array(sequence[i + 1], dtype=float)

        segment_path = prm_plan(env, start=segment_start, goal=segment_goal, roadmap=roadmap, **kwargs)

        if segment_path is None:
            return None

        if len(full_path) == 0:
            full_path.append(segment_path)
        else:
            full_path.append(segment_path[1:])

    return np.vstack(full_path)


# Convenience interface
def solve(env: Any, **kwargs) -> Optional[np.ndarray]:
    """
    Solve planning problem with PRM.

    Args:
        env: Environment
        **kwargs: Additional arguments

    Returns:
        Path as (N, 2) array, or None
    """
    return prm_plan(env, **kwargs)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("PRM Path Planner")
    print("=" * 70)

    # Create test environment
    class MockEnv:
        def __init__(self):
            self.start_pos = np.array([0.0, 0.0])
            self.goal_pos = np.array([10.0, 10.0])
            self.x_min, self.x_max = -1.0, 11.0
            self.y_min, self.y_max = -1.0, 11.0
            self.obstacles = [
                (0, 5.0, 5.0, 1.5),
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

    # Test
    print("\nTest 1: PRM Planning")
    env = MockEnv()

    path = solve(env, num_samples=500, k_neighbors=10)

    if path is not None:
        print(f"✓ Path found!")
        print(f"  Waypoints: {len(path)}")
        print(f"  Path length: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.2f}m")

        # Visualize
        plt.figure(figsize=(8, 8))

        # Plot obstacles
        for obs_type, x, y, r in env.obstacles:
            circle = plt.Circle((x, y), r, color='red', alpha=0.3)
            plt.gca().add_patch(circle)

        # Plot path
        plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='PRM Path')
        plt.scatter(path[:, 0], path[:, 1], c='blue', s=30)

        # Plot start/goal
        plt.scatter(*env.start_pos, c='green', s=200, marker='o', label='Start', zorder=5)
        plt.scatter(*env.goal_pos, c='red', s=200, marker='*', label='Goal', zorder=5)

        plt.xlim(env.x_min, env.x_max)
        plt.ylim(env.y_min, env.y_max)
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('PRM Path Planning')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

        output_path = "prm_demo.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Visualization saved to: {output_path}")

    else:
        print(f"✗ Path not found")

    print("\n" + "=" * 70)
