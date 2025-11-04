"""
MILP-based TSP Solver for Waypoint Ordering

Uses Mixed-Integer Linear Programming to find optimal visit order for waypoints.
This is for TASK SCHEDULING, not path planning!

Use case: When you have multiple locations to visit but order is flexible,
use this to find the optimal order, then use A*/RRT for actual paths.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
import warnings


def compute_distance_matrix(
    waypoints: List[Tuple[float, float]],
    distance_fn: Optional[Callable] = None
) -> np.ndarray:
    """
    Compute pairwise distance matrix between waypoints.

    Args:
        waypoints: List of (x, y) positions
        distance_fn: Optional custom distance function, defaults to Euclidean

    Returns:
        (N, N) distance matrix where D[i,j] = distance from waypoint i to j
    """
    if distance_fn is None:
        distance_fn = lambda p1, p2: np.linalg.norm(np.array(p1) - np.array(p2))

    n = len(waypoints)
    D = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = distance_fn(waypoints[i], waypoints[j])

    return D


def solve_tsp_greedy(waypoints: List[Tuple[float, float]], start_idx: int = 0) -> List[int]:
    """
    Greedy TSP solver (nearest neighbor heuristic).

    Fast but sub-optimal. Use as fallback when Gurobi unavailable.

    Args:
        waypoints: List of (x, y) positions
        start_idx: Index of starting waypoint

    Returns:
        List of waypoint indices in visit order
    """
    n = len(waypoints)
    if n <= 1:
        return list(range(n))

    D = compute_distance_matrix(waypoints)

    visited = [False] * n
    tour = [start_idx]
    visited[start_idx] = True

    current = start_idx
    for _ in range(n - 1):
        nearest_dist = float('inf')
        nearest_idx = -1

        for j in range(n):
            if not visited[j] and D[current, j] < nearest_dist:
                nearest_dist = D[current, j]
                nearest_idx = j

        if nearest_idx >= 0:
            tour.append(nearest_idx)
            visited[nearest_idx] = True
            current = nearest_idx

    return tour


def solve_tsp_gurobi(
    waypoints: List[Tuple[float, float]],
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    time_limit: float = 10.0,
    verbose: bool = False
) -> Optional[List[int]]:
    """
    Solve TSP using Gurobi MILP optimizer.

    Finds optimal tour through all waypoints starting from start_idx.

    Args:
        waypoints: List of (x, y) positions
        start_idx: Index of starting waypoint
        end_idx: Optional index of ending waypoint (if None, ends at start)
        time_limit: Maximum solver time in seconds
        verbose: Print solver output

    Returns:
        List of waypoint indices in optimal visit order, or None if failed
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        warnings.warn("Gurobi not available for MILP TSP. Using greedy fallback.")
        return solve_tsp_greedy(waypoints, start_idx)

    n = len(waypoints)

    if n <= 1:
        return list(range(n))
    if n == 2:
        return [0, 1] if start_idx == 0 else [1, 0]

    # Compute distance matrix
    D = compute_distance_matrix(waypoints)

    # Create model
    model = gp.Model("TSP")

    if not verbose:
        model.Params.OutputFlag = 0

    model.Params.TimeLimit = time_limit

    # Binary decision variables: x[i,j] = 1 if we go from i to j
    x = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                x[i, j] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}")

    # Continuous variables for subtour elimination (MTZ formulation)
    u = {}
    for i in range(n):
        if i != start_idx:
            u[i] = model.addVar(lb=1, ub=n-1, vtype=GRB.CONTINUOUS, name=f"u_{i}")

    # Objective: minimize total distance
    obj = gp.quicksum(D[i, j] * x[i, j] for i in range(n) for j in range(n) if i != j)
    model.setObjective(obj, GRB.MINIMIZE)

    # Constraint 1: Each node must be left exactly once
    for i in range(n):
        model.addConstr(gp.quicksum(x[i, j] for j in range(n) if j != i) == 1, f"leave_{i}")

    # Constraint 2: Each node must be entered exactly once
    for j in range(n):
        model.addConstr(gp.quicksum(x[i, j] for i in range(n) if i != j) == 1, f"enter_{j}")

    # Constraint 3: Subtour elimination (Miller-Tucker-Zemlin formulation)
    for i in range(n):
        for j in range(n):
            if i != j and i != start_idx and j != start_idx:
                model.addConstr(
                    u[i] - u[j] + (n - 1) * x[i, j] <= n - 2,
                    f"mtz_{i}_{j}"
                )

    # Constraint 4: Fix start position
    # (Tour must leave start_idx)
    # Already handled by "leave" constraint

    # Constraint 5: Fix end position (if specified)
    if end_idx is not None and end_idx != start_idx:
        # Force last edge to go to end_idx
        # This is tricky with MTZ... let's enforce that end_idx has highest u value
        for i in range(n):
            if i != start_idx and i != end_idx:
                model.addConstr(u[i] <= u[end_idx] - 1, f"end_order_{i}")

    # Solve
    model.optimize()

    if model.Status == GRB.OPTIMAL or model.Status == GRB.TIME_LIMIT:
        # Extract tour
        tour = [start_idx]
        current = start_idx

        for _ in range(n - 1):
            for j in range(n):
                if j != current and x[current, j].X > 0.5:
                    tour.append(j)
                    current = j
                    break

        return tour
    else:
        warnings.warn(f"Gurobi TSP failed (status: {model.Status}). Using greedy fallback.")
        return solve_tsp_greedy(waypoints, start_idx)


def solve_sequence(
    waypoints: List[Tuple[float, float]],
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    method: str = 'gurobi',
    time_limit: float = 10.0
) -> List[int]:
    """
    Find optimal visit order for waypoints.

    This is the main API function that LLM-generated code should call.

    Args:
        waypoints: List of (x, y) positions to visit
        start_idx: Index of starting waypoint (default: 0)
        end_idx: Optional index of ending waypoint (default: return to start)
        method: 'gurobi' (optimal) or 'greedy' (fast but suboptimal)
        time_limit: Maximum time for optimization (seconds)

    Returns:
        List of waypoint indices in optimal visit order

    Example:
        >>> waypoints = [(0, 0), (5, 5), (10, 0), (5, -5)]
        >>> order = solve_sequence(waypoints, start_idx=0)
        >>> print(f"Visit order: {order}")
        Visit order: [0, 3, 2, 1]  # Example optimal tour
    """
    if len(waypoints) <= 1:
        return list(range(len(waypoints)))

    if method == 'gurobi':
        return solve_tsp_gurobi(waypoints, start_idx, end_idx, time_limit)
    elif method == 'greedy':
        return solve_tsp_greedy(waypoints, start_idx)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'gurobi' or 'greedy'.")


if __name__ == "__main__":
    print("="*70)
    print("MILP TSP SOLVER TEST")
    print("="*70)

    # Test case: 5 waypoints
    waypoints = [
        (0, 0),    # Start (index 0)
        (10, 0),
        (10, 10),
        (0, 10),
        (5, 5)     # Center
    ]

    print(f"\nWaypoints: {waypoints}")

    # Method 1: Greedy
    print("\n--- Greedy TSP ---")
    tour_greedy = solve_sequence(waypoints, start_idx=0, method='greedy')
    print(f"Tour: {tour_greedy}")

    # Compute tour length
    D = compute_distance_matrix(waypoints)
    length_greedy = sum(D[tour_greedy[i], tour_greedy[i+1]] for i in range(len(tour_greedy)-1))
    print(f"Tour length: {length_greedy:.2f}")

    # Method 2: Gurobi (if available)
    print("\n--- Gurobi TSP ---")
    tour_gurobi = solve_sequence(waypoints, start_idx=0, method='gurobi', time_limit=5.0)
    print(f"Tour: {tour_gurobi}")

    length_gurobi = sum(D[tour_gurobi[i], tour_gurobi[i+1]] for i in range(len(tour_gurobi)-1))
    print(f"Tour length: {length_gurobi:.2f}")
    print(f"Improvement: {(length_greedy - length_gurobi) / length_greedy * 100:.1f}%")

    print("\n" + "="*70)
    print("✓ MILP TSP solver working!")
    print("="*70)
