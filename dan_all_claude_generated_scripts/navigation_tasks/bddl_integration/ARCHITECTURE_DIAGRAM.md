# BDDL Navigation Framework - Architecture & Block Diagram

## System Overview

The BDDL Navigation Framework is a hierarchical robot planning system that converts high-level natural language task descriptions into collision-free navigation paths using a hybrid MILP + motion planning approach.

---

## Top-Level Block Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    BDDL NAVIGATION FRAMEWORK                                │
│                                                                             │
│  Input: BDDL NL Task JSON (str)                                            │
│  Output: Navigation Path (np.ndarray[N,2], float)                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │         1. TASK PARSING & SIMPLIFICATION          │
        │                                                   │
        │  Input:  nl_description.json (str path)           │
        │  Output: NavigationTask (dataclass)               │
        └───────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
        ┌────────────────────┐          ┌────────────────────┐
        │  BDDL NL Parser    │          │  LLM Constraint    │
        │                    │          │    Analyzer        │
        │  Type: Python obj  │          │  Type: LLM API     │
        │  Returns:          │          │  Returns:          │
        │  - task_name: str  │          │  - temporal: bool  │
        │  - waypoints: List │          │  - spatial: bool   │
        │  - constraints     │          │  - complexity:     │
        │                    │          │    float [0-1]     │
        └────────────────────┘          └────────────────────┘
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │         2. SEMANTIC LOCATION MAPPING              │
        │                                                   │
        │  Input:  Waypoint names (List[str])               │
        │  Output: 2D coordinates (List[Tuple[float,float]])│
        └───────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
        ┌────────────────────┐          ┌────────────────────┐
        │  Object Resolution │          │  Room Resolution   │
        │                    │          │                    │
        │  - B1K Parser      │          │  - Heuristic       │
        │  - Fuzzy Matching  │          │  - Fallback to     │
        │  - Returns:        │          │    scene median    │
        │    position_2d:    │          │  - confidence:     │
        │    np.ndarray[2]   │          │    float [0-1]     │
        └────────────────────┘          └────────────────────┘
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │      3. APPROACH POSITION CALCULATION             │
        │                                                   │
        │  Input:  Object position (Tuple[float, float])    │
        │  Output: Navigable position (Tuple[float, float]) │
        │                                                   │
        │  Algorithm: Circular search in binary map         │
        │  - search_radius: float (default 3.0m)            │
        │  - samples: int (default 48)                      │
        └───────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │         4. PLANNER SELECTION                      │
        │                                                   │
        │  Input:  Task constraints (dataclass)             │
        │  Output: Planner name (str)                       │
        │                                                   │
        │  Decision Logic:                                  │
        │  - temporal constraints? → MILP/Hybrid            │
        │  - complexity > 0.5? → MILP/Hybrid                │
        │  - waypoints > 2? → Hybrid                        │
        │  - else → A*/RRT                                  │
        └───────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      5. HYBRID PLANNER (Two-Stage)                          │
│                                                                             │
│              ╔═══════════════════════════════════════════╗                 │
│              ║        STAGE 1: TASK PLANNING (MILP)      ║                 │
│              ╚═══════════════════════════════════════════╝                 │
│                                                                             │
│   Input:  - start_pos: np.ndarray[2]                                       │
│           - goal_pos: np.ndarray[2]                                        │
│           - waypoints: List[Tuple[float, float]]                           │
│           - obstacles: List[Tuple[int, float, float, float]]               │
│                                                                             │
│   ┌────────────────────────────────────────────────────────────┐           │
│   │  GUROBI MILP Solver                                        │           │
│   │                                                            │           │
│   │  Decision Variables:                                       │           │
│   │  - x[i], y[i]: float  (path waypoint positions)           │           │
│   │  - b[i,k,j]: binary   (obstacle avoidance indicators)     │           │
│   │                                                            │           │
│   │  Constraints:                                              │           │
│   │  1. Start/Goal: x[0]=start, x[N]=goal                     │           │
│   │  2. Bounds: x_min ≤ x[i] ≤ x_max                          │           │
│   │  3. Step size: ||p[i+1] - p[i]|| ≤ max_step               │           │
│   │  4. Waypoint visiting: ||p[i] - wp[k]|| ≤ threshold       │           │
│   │  5. Obstacle avoidance (Big-M):                           │           │
│   │     - x[i] ≥ ox + r + margin - M(1-b[i,k,0])  OR          │           │
│   │     - x[i] ≤ ox - r - margin + M(1-b[i,k,1])  OR          │           │
│   │     - y[i] ≥ oy + r + margin - M(1-b[i,k,2])  OR          │           │
│   │     - y[i] ≤ oy - r - margin + M(1-b[i,k,3])              │           │
│   │     - Σ b[i,k,j] ≥ 1  (at least one satisfied)            │           │
│   │                                                            │           │
│   │  Objective: minimize Σ ||p[i+1] - p[i]||                  │           │
│   │                                                            │           │
│   │  Output: coarse_path: np.ndarray[num_points, 2]           │           │
│   │          (or None if infeasible)                          │           │
│   └────────────────────────────────────────────────────────────┘           │
│                                │                                            │
│                                ▼                                            │
│   ┌────────────────────────────────────────────────────────────┐           │
│   │  Waypoint Sequence Extraction                              │           │
│   │                                                            │           │
│   │  Input:  coarse_path (from MILP)                           │           │
│   │  Output: ordered_waypoints: List[np.ndarray[2]]            │           │
│   │                                                            │           │
│   │  Logic: start → required_waypoints (in order) → goal       │           │
│   └────────────────────────────────────────────────────────────┘           │
│                                │                                            │
│                                ▼                                            │
│              ╔═══════════════════════════════════════════╗                 │
│              ║     STAGE 2: MOTION PLANNING (A*/RRT)     ║                 │
│              ╚═══════════════════════════════════════════╝                 │
│                                                                             │
│   For each consecutive waypoint pair (wp[i] → wp[i+1]):                    │
│                                                                             │
│   ┌────────────────────────────────────────────────────────────┐           │
│   │  Segment Environment Creation                              │           │
│   │                                                            │           │
│   │  - start_pos: wp[i]                                        │           │
│   │  - goal_pos: wp[i+1]                                       │           │
│   │  - Copy: binary_map, obstacles, world_to_pixel()          │           │
│   └────────────────────────────────────────────────────────────┘           │
│                                │                                            │
│                ┌───────────────┴───────────────┐                           │
│                ▼                               ▼                           │
│   ┌─────────────────────┐          ┌─────────────────────┐                │
│   │  A* Planner         │          │  RRT Planner        │                │
│   │                     │          │                     │                │
│   │  Input: SegmentEnv  │          │  Input: SegmentEnv  │                │
│   │  Algorithm:         │          │  Algorithm:         │                │
│   │  - Grid search      │          │  - Random sampling  │                │
│   │  - 8-connected      │          │  - Tree growth      │                │
│   │  - Heuristic: L2    │          │  - Goal bias: 0.1   │                │
│   │                     │          │  - max_iter: 10000  │                │
│   │  Output:            │          │  Output:            │                │
│   │  segment_path:      │          │  segment_path:      │                │
│   │  np.ndarray[M, 2]   │          │  np.ndarray[M, 2]   │                │
│   └─────────────────────┘          └─────────────────────┘                │
│                │                               │                           │
│                └───────────────┬───────────────┘                           │
│                                ▼                                            │
│   ┌────────────────────────────────────────────────────────────┐           │
│   │  Path Stitching                                            │           │
│   │                                                            │           │
│   │  Concatenate all segment paths (skip duplicate points)     │           │
│   │                                                            │           │
│   │  Output: complete_path: np.ndarray[N_total, 2]             │           │
│   └────────────────────────────────────────────────────────────┘           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │         6. PATH VALIDATION                        │
        │                                                   │
        │  Input:  Path (np.ndarray[N, 2])                  │
        │  Output: Success (bool) + Metrics (dict)          │
        │                                                   │
        │  Checks:                                          │
        │  1. Start position match (threshold: 0.5m)        │
        │  2. Goal position match (threshold: 0.5m)         │
        │  3. Bounds check (x_min ≤ x ≤ x_max)              │
        │  4. Collision check (binary map)                  │
        │  5. Waypoint visiting (approach distances)        │
        │                                                   │
        │  Metrics:                                         │
        │  - path_length: float                             │
        │  - waypoints_visited: List[bool]                  │
        │  - tracking_error: float                          │
        └───────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │         FINAL OUTPUT                              │
        │                                                   │
        │  PlanningResult (dataclass):                      │
        │  - success: bool                                  │
        │  - path: np.ndarray[N, 2] or None                 │
        │  - path_length: float                             │
        │  - planning_time: float                           │
        │  - planner_used: str                              │
        │  - error_message: str or None                     │
        └───────────────────────────────────────────────────┘
```

---

## Data Types Reference

### Core Data Structures

```python
# Navigation Task
@dataclass
class NavigationTask:
    task_name: str                    # e.g., "Bringing Water"
    description: str                  # NL description
    waypoints: List[Waypoint]         # Ordered waypoints to visit
    constraints: List[Constraint]     # Task constraints

@dataclass
class Waypoint:
    name: str                         # Semantic name (e.g., "kitchen")
    action: str                       # Action type (e.g., "navigate", "grasp_from")
    position: Optional[Tuple[float, float]]  # Resolved 2D position

# Semantic Location
@dataclass
class SemanticLocation:
    name: str                         # Resolved name
    location_type: str                # "room", "object", "region"
    position_2d: np.ndarray           # [x, y] in meters
    bounding_box: Optional[Tuple[float, float, float, float]]  # (x_min, y_min, x_max, y_max)
    confidence: float                 # [0.0, 1.0]
    metadata: Optional[Dict]          # Additional info

# Planning Result
@dataclass
class PlanningResult:
    success: bool                     # Planning succeeded?
    path: Optional[np.ndarray]        # [N, 2] waypoints in meters
    path_length: float                # Total path length (meters)
    planning_time: float              # Time taken (seconds)
    planner_used: str                 # "hybrid", "milp", "astar", "rrt"
    error_message: Optional[str]      # Error if failed
    waypoints_visited: List[bool]     # Per-waypoint success
    tracking_error: float             # Distance to goal (meters)
```

### Signal Types by Module

| Module | Input Type | Output Type |
|--------|-----------|-------------|
| **BDDL Parser** | `str` (JSON path) | `NavigationTask` |
| **LLM Analyzer** | `str` (NL text) | `LLMConstraintAnalysis` |
| **Semantic Mapper** | `str` (waypoint name) | `SemanticLocation` or `None` |
| **Approach Finder** | `Tuple[float, float]` | `Tuple[float, float]` or `None` |
| **Planner Selector** | `NavigationTask` | `str` (planner name) |
| **MILP Solver** | `Environment`, `List[Tuple]` | `np.ndarray[N,2]` or `None` |
| **A* Planner** | `Environment` | `np.ndarray[N,2]` or `None` |
| **RRT Planner** | `Environment`, `int` (max_iter) | `np.ndarray[N,2]` or `None` |
| **Hybrid Planner** | `Environment`, `str` (motion_planner) | `np.ndarray[N,2]` or `None` |
| **Path Validator** | `np.ndarray[N,2]`, `Environment` | `Dict[str, Any]` |

---

## Feedback Loops

### 1. Planner Selection Feedback Loop

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│  Task Constraints ──→ Planner Selector ──→ Planner      │
│        ▲                                        │       │
│        │                                        ▼       │
│        │                                   Planning     │
│        │                                   Success?     │
│        │                                        │       │
│        │              NO ← ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘       │
│        │             (Try fallback)                     │
│        │                                                │
│        └────────────────────────────────────────────────┘
```

**Implementation**: Currently manual fallback (MILP → scipy if Gurobi fails)

### 2. Approach Position Refinement Loop

```
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  Object Position ──→ Find Closest Navigable ──→ Check   │
│                            ▲                      │      │
│                            │                      ▼      │
│                            │                   Valid?    │
│                            │                      │      │
│                            NO ← ─ ─ ─ ─ ─ ─ ─ ─ ─┘      │
│                      (Increase search radius)            │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

**Implementation**: Expanding circular search (0.3m → 3.0m in 8 steps)

### 3. MILP Retry with Relaxed Constraints

```
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  MILP Problem ──→ Gurobi Solve ──→ Feasible?            │
│        ▲                              │                  │
│        │                              ▼                  │
│        │                             NO                  │
│        │                              │                  │
│        └───── Reduce obstacles ───────┘                  │
│            (15 → 10 → 5 closest)                         │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

**Implementation**: Smart obstacle selection (prioritize closest to critical positions)

---

## Processing Pipeline Flow

```
Time ──────────────────────────────────────────────────────────▶

Stage 1: Parsing        [~0.1s]
  │ BDDL NL JSON → NavigationTask
  └─▶ waypoints: List[str]

Stage 2: Mapping        [~0.5s]
  │ Semantic names → 2D coordinates
  │ - Object resolution
  │ - Room inference
  └─▶ positions: List[Tuple[float, float]]

Stage 3: Approach       [~1.0s]
  │ Object positions → Navigable positions
  │ - Binary map search
  │ - Circular sampling
  └─▶ navigable_positions: List[Tuple[float, float]]

Stage 4: Planning       [~5-60s]
  │
  ├─▶ MILP (Gurobi)    [~0.1-1s]
  │   └─▶ Waypoint sequence
  │
  └─▶ Motion Planning   [~5-60s]
      ├─▶ A* per segment  [~2-10s each]
      └─▶ RRT per segment [~5-20s each]

Stage 5: Validation     [~0.1s]
  │ Check collisions, waypoints, bounds
  └─▶ PlanningResult

Total: ~6-62s (typical: ~10-20s)
```

---

## Key Parameters & Tuning

### MILP (Gurobi)
- `num_points`: 30 (coarse waypoints for task planning)
- `obstacle_margin`: 0.3m
- `max_obstacles`: 15 (closest to critical positions)
- `time_limit`: 30s
- `Big-M constant`: 100.0

### RRT
- `max_iterations`: 10000
- `step_size`: 0.5m
- `goal_bias`: 0.1
- `goal_tolerance`: 0.5m

### A*
- `connectivity`: 8-connected
- `heuristic`: Euclidean distance
- `cost`: straight=1.0, diagonal=√2

### Approach Position Finder
- `search_radius`: 3.0m
- `num_samples`: 48 (angular)
- `min_radius`: 0.3m
- `steps`: 8

---

## Dependencies

```
External Libraries:
- gurobipy (MILP solver, commercial license required)
- numpy (array operations)
- openai (LLM API, optional)

Internal Modules:
- b1k_object_parser (scene parsing)
- b1k_planning_apis (A*, RRT implementations)
- behavior-1k-assets (3D scene data)
```

---

## Error Handling Strategy

1. **Waypoint Resolution Failure**
   - Skip low-confidence waypoints (< 0.5)
   - Use next resolvable waypoint as start
   - Log skipped waypoints

2. **MILP Infeasibility**
   - Fall back to direct waypoint sequence
   - Proceed to motion planning anyway

3. **Motion Planning Failure**
   - Try increasing iterations
   - Fall back to straight-line path (testing only)
   - Report failure with diagnostic message

4. **Validation Failure**
   - Report specific failure (collision, waypoint miss, etc.)
   - Include closest approach distances for debugging

---

## Future Enhancements

1. **Adaptive Parameter Tuning**
   - Auto-adjust RRT iterations based on complexity
   - Dynamic obstacle margin based on environment density

2. **Learning-Based Components**
   - Learn optimal planner selection from task features
   - Train approach position predictor

3. **Parallel Planning**
   - Run multiple planners concurrently
   - Select best result

4. **Closed-Loop Replanning**
   - Monitor execution
   - Replan on obstacles/failures

---

*Generated: 2025-10-31*
*Framework Version: 1.0*
*Author: Claude (Anthropic)*
