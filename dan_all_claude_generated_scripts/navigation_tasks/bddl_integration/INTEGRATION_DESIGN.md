# BDDL NL Task Integration with AUDR-style Planning Framework

## Architecture Overview

### Current Framework (AUDR-B1K)
- **Input**: B1K scene directory → random start/goal positions
- **Planning**: LLM selects algorithm (A*, RRT) → generates code
- **Output**: 2D path from start to goal
- **Limitation**: Simple point-to-point navigation, no task semantics

### Enhanced Framework (BDDL-NL + AUDR-B1K)
- **Input**: BDDL NL task description + B1K scene
- **Task Parsing**: Extract navigation waypoints from NL description
- **Location Mapping**: Map semantic locations to (x,y) coordinates
- **Planning**: LLM selects from expanded algorithm set (A*, RRT, MILP, PRM, RRT*)
- **Output**: Multi-waypoint path satisfying task constraints

---

## Integration Components

### 1. BDDL NL Task Parser (`bddl_nl_task_parser.py`)

**Purpose**: Parse BDDL NL descriptions to extract navigation requirements.

**Input**:
```json
{
  "task_name": "bringing_water",
  "steps": [
    "Go to the kitchen.",
    "Approach the electric_refrigerator1.",
    "Open the electric_refrigerator1.",
    "Grasp 2 bottles from the electric_refrigerator1.",
    "Approach the coffee_table1.",
    "Place the 2 bottles on top of the coffee_table1."
  ],
  "description": "..."
}
```

**Output**:
```python
NavigationTask {
  'task_name': 'bringing_water',
  'waypoints': [
    {'type': 'room', 'name': 'kitchen'},
    {'type': 'object', 'name': 'electric_refrigerator', 'id': 1},
    {'type': 'object', 'name': 'coffee_table', 'id': 1}
  ],
  'constraints': {
    'visit_order': True,  # Must visit in sequence
    'min_distance': 0.5,  # Min distance to object to "approach"
    'avoid_objects': []   # Objects to avoid
  }
}
```

**Methods**:
- `parse_bddl_nl_task(task_json_path)` → NavigationTask
- `extract_waypoints(steps)` → List[Waypoint]
- `extract_room_names(steps)` → List[str]
- `extract_object_names(steps)` → List[str]

---

### 2. Semantic Location Mapper (`semantic_location_mapper.py`)

**Purpose**: Map semantic locations (rooms, objects) to (x,y) coordinates in B1K scene.

**Functionality**:
- Load B1K scene with object metadata
- Create spatial index of objects and rooms
- Resolve semantic queries to positions

**Methods**:
```python
def get_room_center(room_name: str) -> Tuple[float, float]:
    """Get center position of a room."""

def get_object_position(object_name: str, object_id: int) -> Tuple[float, float]:
    """Get position of specific object instance."""

def find_nearest_object(object_type: str, position: Tuple[float, float]) -> dict:
    """Find nearest object of given type to position."""

def get_room_boundary(room_name: str) -> Polygon:
    """Get room boundary polygon."""
```

---

### 3. Multi-Waypoint Task Environment (`bddl_multi_waypoint_env.py`)

**Purpose**: Extend B1KPlanningEnv to support multi-waypoint navigation tasks.

**Class**: `BDDLMultiWaypointEnv(B1KPlanningEnv)`

**Additional Attributes**:
```python
self.waypoints = [(x1, y1), (x2, y2), ..., (xn, yn)]
self.current_waypoint_idx = 0
self.waypoint_reached_threshold = 0.5  # meters
self.must_visit_in_order = True
self.task_description_nl = "Go to kitchen. Approach refrigerator. ..."
```

**Enhanced Methods**:
```python
def evaluate(self, path: np.ndarray) -> dict:
    """Check if path visits all waypoints in order."""
    # Check:
    # - Path passes within threshold of each waypoint
    # - Waypoints visited in correct order (if required)
    # - No collisions
    # - Path is continuous

def get_next_waypoint(self) -> Tuple[float, float]:
    """Get next unvisited waypoint."""

def distance_to_waypoint(self, position, waypoint_idx) -> float:
    """Calculate distance from position to waypoint."""
```

---

### 4. MILP Path Planner (`b1k_planning_apis/milp_planner.py`)

**Purpose**: Optimize path using Mixed Integer Linear Programming.

**Formulation**:
```
Variables:
- x[i], y[i]: Position at step i
- b[i,j]: Binary variable for obstacle avoidance
- d[i]: Distance to next waypoint

Objective:
- Minimize: Σ ||p[i+1] - p[i]||  (total path length)
OR
- Minimize: Σ d[i]^2  (smooth path)

Constraints:
- Start constraint: (x[0], y[0]) = start_pos
- Goal constraint: (x[N], y[N]) = goal_pos
- Waypoint constraints: (x[k], y[k]) within threshold of waypoint_k
- Obstacle avoidance: b[i,j] * M >= distance(p[i], obstacle[j]) - r[j]
- Bounds: x_min <= x[i] <= x_max, y_min <= y[i] <= y_max
- Continuity: ||p[i+1] - p[i]|| <= max_step_size
```

**Libraries**: cvxpy, PuLP, or Gurobi

**Advantages**:
- Guarantees optimality (global optimal if convex)
- Can handle complex constraints
- Good for multi-waypoint optimization
- Can include energy/fuel costs

**Implementation**:
```python
def solve_sequence(env, waypoints=None, method='cvxpy'):
    """
    Solve path planning as MILP problem.

    Args:
        env: Environment with obstacles and bounds
        waypoints: List of (x,y) positions to visit
        method: 'cvxpy', 'pulp', or 'gurobi'

    Returns:
        path: (N, 2) numpy array
    """
```

---

### 5. Additional Planning Methods

#### RRT* (`b1k_planning_apis/rrt_star.py`)
- Optimal version of RRT
- Rewires tree for better paths
- Asymptotically optimal

#### PRM (`b1k_planning_apis/prm.py`)
- Probabilistic Roadmap
- Good for multi-query scenarios
- Precompute roadmap, reuse for multiple queries

#### Potential Fields (`b1k_planning_apis/potential_fields.py`)
- Attractive force to goal
- Repulsive force from obstacles
- Fast but can get stuck in local minima

#### Trajectory Optimization (`b1k_planning_apis/trajectory_opt.py`)
- Optimize smooth trajectory
- Can include dynamics constraints
- Uses optimization (e.g., scipy.optimize, casadi)

---

### 6. Enhanced API Descriptions

Update `b1k_api_descriptions.py` with new methods:

```python
api_descriptions["milp"] = """MILP (Mixed Integer Linear Programming) path planner.
Input: start, goal, waypoints, obstacles, bounds
Output: (N, 2) optimal path visiting all waypoints
Best for: Multi-waypoint optimization, complex constraints, guaranteed optimality
Computational complexity: NP-hard but practical for moderate problem sizes
Requires: cvxpy or PuLP library
Usage: from b1k_planning_apis.milp_planner import solve_sequence as solve_sequence_milp"""

api_descriptions["rrt_star"] = """RRT* (optimal RRT) path planner.
Input: start, goal, obstacles, bounds
Output: (N, 2) asymptotically optimal path
Best for: When path quality is critical, complex environments
Computational complexity: O(n log n) where n is samples
Usage: from b1k_planning_apis.rrt_star import solve_sequence as solve_sequence_rrt_star"""

api_descriptions["prm"] = """PRM (Probabilistic Roadmap) path planner.
Input: start, goal, obstacles, bounds, num_nodes
Output: (N, 2) path using precomputed roadmap
Best for: Multiple queries in same environment, preprocessing acceptable
Computational complexity: O(n^2) preprocessing, O(n log n) query
Usage: from b1k_planning_apis.prm import solve_sequence as solve_sequence_prm"""

api_descriptions["potential_fields"] = """Potential Fields path planner.
Input: start, goal, obstacles, bounds
Output: (N, 2) path following gradient descent
Best for: Fast approximate solutions, simple environments
Computational complexity: O(n) where n is steps
Limitation: Can get stuck in local minima
Usage: from b1k_planning_apis.potential_fields import solve_sequence as solve_sequence_potential_fields"""

api_descriptions["trajectory_opt"] = """Trajectory Optimization path planner.
Input: start, goal, waypoints, obstacles, dynamics constraints
Output: (N, 2) smooth optimized trajectory
Best for: When smoothness and dynamics are important
Computational complexity: Depends on solver, typically O(n^3)
Usage: from b1k_planning_apis.trajectory_opt import solve_sequence as solve_sequence_trajectory_opt"""
```

---

### 7. Unified Task Interface (`bddl_task_interface.py`)

**Purpose**: Provide unified interface for creating tasks from BDDL NL descriptions.

**Main Function**:
```python
def create_task_from_bddl_nl(
    bddl_nl_json_path: str,
    scene_dir: str,
    floor: int = 0,
    **kwargs
) -> BDDLMultiWaypointEnv:
    """
    Create planning task from BDDL NL description.

    Args:
        bddl_nl_json_path: Path to NL description JSON
        scene_dir: Path to B1K scene
        floor: Floor number

    Returns:
        BDDLMultiWaypointEnv instance ready for planning
    """
    # 1. Parse BDDL NL task
    task = parse_bddl_nl_task(bddl_nl_json_path)

    # 2. Load B1K scene
    scene_config = load_b1k_scene(scene_dir, floor=floor)

    # 3. Map semantic locations to coordinates
    mapper = SemanticLocationMapper(scene_config)
    waypoints = []
    for wp in task.waypoints:
        if wp['type'] == 'room':
            pos = mapper.get_room_center(wp['name'])
        elif wp['type'] == 'object':
            pos = mapper.get_object_position(wp['name'], wp.get('id', 1))
        waypoints.append(pos)

    # 4. Create multi-waypoint environment
    env = BDDLMultiWaypointEnv(
        scene_config=scene_config,
        waypoints=waypoints,
        task_description=task.description,
        must_visit_in_order=task.constraints.get('visit_order', True),
        **kwargs
    )

    return env
```

---

### 8. Enhanced LLM Orchestrator (`run_bddl_nl_llm_planner.py`)

**Modifications to `run_b1k_llm_planner.py`**:

1. **Accept BDDL NL task as input**:
```python
parser.add_argument("--bddl_nl_task", type=str,
                   help="Path to BDDL NL task JSON")
parser.add_argument("--task_dataset_dir", type=str,
                   help="Path to task dataset directory")
```

2. **Create task from BDDL NL**:
```python
if args.bddl_nl_task:
    env = create_task_from_bddl_nl(
        args.bddl_nl_task,
        args.scene_dir,
        floor=args.floor
    )
else:
    # Fall back to random start/goal
    env = create_b1k_planning_env(...)
```

3. **Enhanced prompt with task semantics**:
```python
prompt = f"Task: {env.task_description_nl}\n\n"
prompt += f"You need to plan a path that:\n"
prompt += f"- Starts at {env.waypoints[0]}\n"
prompt += f"- Visits waypoints: {env.waypoints[1:-1]}\n"
prompt += f"- Ends at {env.waypoints[-1]}\n"
prompt += f"- Must visit in order: {env.must_visit_in_order}\n\n"
prompt += "Available planning APIs:\n"
prompt += format_api_list_for_prompt()
```

4. **Multi-waypoint evaluation**:
```python
result = env.evaluate(path)
# Now checks all waypoints, not just start/goal
```

---

## Data Flow

```
BDDL NL Task Dataset
    ↓
[bddl_nl_task_parser.py]
    ↓
NavigationTask (semantic waypoints)
    ↓
[semantic_location_mapper.py] + B1K Scene Data
    ↓
Waypoints (x,y coordinates)
    ↓
[bddl_task_interface.py]
    ↓
BDDLMultiWaypointEnv
    ↓
[run_bddl_nl_llm_planner.py]
    ↓
LLM selects planning method (A*, RRT, MILP, PRM, etc.)
    ↓
LLM generates code using selected method
    ↓
[b1k_planning_apis/*] Execute planning
    ↓
Multi-waypoint path
    ↓
[Evaluation] Check waypoints visited, no collisions
    ↓
Result + Visualization
```

---

## Implementation Priority

### Phase 1: Core Integration (High Priority)
1. ✅ Design architecture
2. Implement `bddl_nl_task_parser.py`
3. Implement `semantic_location_mapper.py`
4. Implement `bddl_multi_waypoint_env.py`
5. Implement `bddl_task_interface.py`

### Phase 2: MILP Planner (High Priority)
6. Implement `milp_planner.py` using cvxpy
7. Add MILP to api_descriptions
8. Test MILP on simple scenarios

### Phase 3: Additional Planners (Medium Priority)
9. Implement `rrt_star.py`
10. Implement `prm.py`
11. Implement `potential_fields.py`
12. Update api_descriptions for all

### Phase 4: LLM Integration (High Priority)
13. Modify `run_b1k_llm_planner.py` → `run_bddl_nl_llm_planner.py`
14. Add BDDL NL task loading
15. Enhance prompts with task semantics
16. Test end-to-end

### Phase 5: Testing & Validation (High Priority)
17. Test on all 50 BDDL NL tasks
18. Compare planning methods (A*, RRT, MILP, etc.)
19. Generate performance report
20. Create visualizations

---

## Example Usage

### Option 1: Single Task
```bash
python run_bddl_nl_llm_planner.py \
    --bddl_nl_task ../task_dataset/01_bringing_water/nl_description.json \
    --scene_dir /path/to/Beechwood_1_int \
    --output_dir ./outputs/bringing_water \
    --num_trials 5
```

### Option 2: Batch Processing
```bash
python batch_process_bddl_tasks.py \
    --task_dataset_dir ../task_dataset \
    --scene_dir /path/to/Beechwood_1_int \
    --output_dir ./outputs/all_tasks \
    --methods astar,rrt,milp,rrt_star
```

### Option 3: Programmatic
```python
from bddl_task_interface import create_task_from_bddl_nl
from b1k_planning_apis.milp_planner import solve_sequence as solve_milp

# Load task
env = create_task_from_bddl_nl(
    "task_dataset/01_bringing_water/nl_description.json",
    "/path/to/scene"
)

# Solve with MILP
path = solve_milp(env, waypoints=env.waypoints)

# Evaluate
result = env.evaluate(path)
print(f"Success: {result['success']}")
print(f"Waypoints visited: {result['waypoints_visited']}/{len(env.waypoints)}")

# Visualize
env.visualization(path)
```

---

## Advantages of This Integration

1. **Semantic Task Understanding**:
   - Tasks expressed in natural language
   - Meaningful waypoints (not just random points)
   - Real-world task structure

2. **Algorithm Diversity**:
   - A*: Fast grid-based
   - RRT: Good for complex spaces
   - MILP: Optimal with constraints
   - RRT*: Asymptotically optimal
   - PRM: Multi-query efficient
   - Potential Fields: Fast approximate

3. **LLM Flexibility**:
   - LLM can choose best algorithm for task
   - Can combine multiple methods
   - Learns from feedback

4. **Extensibility**:
   - Easy to add new planning methods
   - Modular architecture
   - Clear interfaces

5. **Real-World Relevance**:
   - Based on BEHAVIOR-1K tasks
   - Reflects actual household activities
   - Useful for embodied AI research

---

## Next Steps

1. Start implementing Phase 1 components
2. Create integration directory structure
3. Implement and test each component
4. Integrate with LLM orchestrator
5. Run experiments on BDDL NL tasks
