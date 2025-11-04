# BDDL Navigation Framework - Usage Guide

Complete guide for running the BDDL Navigation Framework with intelligent planner selection.

---

## Overview

The framework processes BDDL NL tasks through a complete pipeline:

```
BDDL NL Task
    ↓
[Parse] → Extract waypoints & constraints
    ↓
[Simplify] → Create navigation-only description
    ↓
[Select Planner] → Choose A*/RRT vs MILP based on constraints
    ↓
[Execute] → Plan path with selected algorithm
    ↓
[Report] → Comprehensive results & statistics
```

---

## Quick Start

### 1. Process a Single Task

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration

python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json
```

**Output:**
- Automatic planner selection based on task constraints
- Full pipeline execution
- Success/failure report with metrics

### 2. Process All 50 Tasks

```bash
python run_bddl_framework.py --all
```

**Output:**
- Processes all tasks in `../task_dataset/`
- Auto-selects planner for each task
- Generates comprehensive report: `framework_report.txt`
- Saves JSON results: `framework_results.json`

### 3. Force Specific Planner

```bash
# Force A* for all tasks
python run_bddl_framework.py --all --force-planner astar

# Force MILP for complex tasks
python run_bddl_framework.py --all --force-planner milp
```

### 4. Process Subset of Tasks

```bash
# Process first 10 tasks
python run_bddl_framework.py --all --max-tasks 10
```

---

## Command-Line Options

### Required Arguments (pick one)

- `--task PATH` - Process single BDDL task JSON file
- `--all` - Process all tasks in dataset

### Optional Arguments

- `--scene PATH` - B1K scene directory (default: Beechwood_1_int)
- `--task-dataset PATH` - Task dataset directory (default: ../task_dataset)
- `--force-planner {astar,rrt,rrt_star,prm,milp,potential_fields}` - Force specific planner
- `--max-tasks N` - Limit number of tasks to process
- `--report PATH` - Output report file (default: framework_report.txt)
- `--json PATH` - Output JSON file (default: framework_results.json)
- `--quiet` - Suppress verbose output

---

## Pipeline Stages Explained

### Stage 1: Parse BDDL NL Task

Extracts structured information from BDDL task JSON:
- Waypoint names (e.g., "kitchen", "refrigerator", "table")
- Actions (e.g., "navigate", "grasp_from", "approach")
- Task constraints and requirements

### Stage 2: Simplify to Navigation-Only

Creates simplified navigation description:
- **Before**: "Walk to the kitchen, grasp water from refrigerator, approach coffee table"
- **After**: "Navigate from kitchen to coffee_table, passing through electric_refrigerator. Specific approach positions required for some waypoints."

Identifies constraints:
- **Temporal**: "before", "after", "then", "sequence"
- **Spatial**: "near", "approach", "within distance"
- **Ordering**: Must visit waypoints in specific order

Computes complexity score (0-1):
- Based on waypoint count + constraint complexity
- Higher score = more complex task

### Stage 3: Intelligent Planner Selection

**Auto-selection logic:**

```
IF has temporal constraints:
    → Use MILP (required for temporal reasoning)

ELSE IF multiple hard constraints (≥2):
    → Use MILP (optimal for constrained problems)

ELSE IF many waypoints (>3) AND ordered:
    → Use MILP (efficient for multi-waypoint optimization)

ELSE IF complexity score > 0.5:
    → Use MILP (benefits from optimization)

ELSE IF simple (≤2 waypoints, no constraints):
    → Use A* (fastest for simple tasks)

ELSE:
    → Use A* or RRT (sufficient for moderate complexity)
```

**Planner capabilities:**

| Planner | Best For | Pros | Cons |
|---------|----------|------|------|
| **A*** | Simple, 2-3 waypoints | Fast, optimal | Graph-based only |
| **RRT** | Moderate complexity | Fast, any space | Non-optimal |
| **MILP** | Constraints, multi-waypoint | Optimal, handles constraints | Slower |

### Stage 4: Execute Planning

Runs selected planner with task-specific parameters:
- **A***: Standard grid search
- **RRT**: More iterations for complex tasks (5k-10k)
- **MILP**: cvxpy backend, 50 interpolation points

### Stage 5: Evaluation & Reporting

Evaluates path against requirements:
- ✓ Reaches goal?
- ✓ Visits all waypoints?
- ✓ Collision-free?
- ✓ Within bounds?

Reports metrics:
- Path length (meters)
- Number of waypoints
- Execution time (seconds)
- Success/failure reason

---

## Example Workflows

### Example 1: Analyze Single Task

```bash
# See what planner will be selected
python navigation_task_simplifier.py \
    ../task_dataset/01_bringing_water/nl_description.json
```

**Output:**
```
Task: Bringing Water
Complexity: 0.59 / 1.00
Recommended Planner: MILP

Reasoning:
  - Multiple hard constraints (requires MILP)
  - High complexity score (MILP beneficial)
```

Then run it:
```bash
python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json
```

### Example 2: Compare Auto vs Forced Planner

```bash
# Auto-select planner
python run_bddl_framework.py --task task.json --json auto_results.json

# Force A*
python run_bddl_framework.py --task task.json --force-planner astar --json astar_results.json

# Compare results
diff auto_results.json astar_results.json
```

### Example 3: Batch Process with Different Planners

```bash
# Test auto-selection
python run_bddl_framework.py --all --report auto_report.txt

# Test all with A*
python run_bddl_framework.py --all --force-planner astar --report astar_report.txt

# Test all with MILP
python run_bddl_framework.py --all --force-planner milp --report milp_report.txt
```

### Example 4: Custom Scene

```bash
python run_bddl_framework.py --all \
    --scene /datasets/behavior-1k-assets/scenes/Rs_int \
    --report rs_results.txt
```

---

## Understanding Results

### Console Output (Single Task)

```
======================================================================
Processing: 01_bringing_water
======================================================================

[1/4] Parsing BDDL NL task...
  ✓ Parsed: Bringing Water
  ✓ Waypoints: 3

[2/4] Simplifying to navigation-only task...
  ✓ Navigation description: Navigate from kitchen to coffee_table...
  ✓ Constraints: 4
    - Temporal: False
    - Spatial: True
    - Ordering: False
  ✓ Complexity score: 0.59

[3/4] Selecting planner...
  ✓ Selected: MILP
    → Multiple hard constraints (MILP beneficial)
    → High complexity score (MILP beneficial)

[4/4] Executing planning with MILP...
  ✓ SUCCESS!
    Path length: 12.34m
    Waypoints: 50
    Time: 2.145s

======================================================================
Total pipeline time: 3.56s
======================================================================
```

### Report File Format

```
================================================================================
BDDL NAVIGATION FRAMEWORK - COMPREHENSIVE REPORT
================================================================================

OVERALL STATISTICS
Total Tasks: 50
Successful: 42 (84.0%)
Failed: 8 (16.0%)

PLANNER USAGE & PERFORMANCE
ASTAR:
  Used: 15 times
  Success rate: 13/15 (86.7%)

MILP:
  Used: 35 times
  Success rate: 29/35 (82.9%)

CONSTRAINT ANALYSIS
Tasks with temporal constraints: 5
Tasks with spatial constraints: 42
Average complexity score: 0.58

DETAILED RESULTS
Task ID                        Planner  Status   Length(m)  Time(s)
------------------------------------------------------------------------------
01_bringing_water              milp     ✓        12.34      2.14
02_cleaning_table              astar    ✓        8.45       0.32
...
```

### JSON Output Structure

```json
{
  "scene_dir": "/path/to/scene",
  "timestamp": "2025-10-30 12:34:56",
  "total_tasks": 50,
  "successful_tasks": 42,
  "results": [
    {
      "task_id": "01_bringing_water",
      "task_name": "Bringing Water",
      "navigation_description": "Navigate from kitchen to coffee_table...",
      "complexity_score": 0.59,
      "recommended_planner": "milp",
      "planner_used": "milp",
      "selection_reasoning": [
        "→ Multiple hard constraints (MILP beneficial)",
        "→ High complexity score (MILP beneficial)"
      ],
      "planning_success": true,
      "path_length": 12.34,
      "execution_time": 2.145,
      "has_temporal_constraints": false,
      "has_spatial_constraints": true,
      "num_constraints": 4
    }
  ]
}
```

---

## Troubleshooting

### "Could not resolve waypoint"

**Problem:** Semantic location mapper can't find object/room

**Solution:**
1. Check if object exists in scene
2. Try variations: "kitchen" vs "kitchen_floor"
3. Inspect scene objects:
   ```bash
   python semantic_location_mapper.py /path/to/scene --stats
   ```

### "All planners failed"

**Problem:** Task too complex or scene disconnected

**Solution:**
1. Visualize scene to check connectivity
2. Try different planner:
   ```bash
   --force-planner rrt  # More flexible than A*
   ```
3. Check waypoint locations are navigable

### "MILP solver error"

**Problem:** MILP solver (cvxpy) not installed or failing

**Solution:**
1. Install cvxpy:
   ```bash
   pip install cvxpy
   ```
2. Fallback to A*:
   ```bash
   --force-planner astar
   ```

### "Scene not found"

**Problem:** Scene directory path incorrect

**Solution:**
```bash
# List available scenes
ls /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/

# Use full path
python run_bddl_framework.py --all --scene /full/path/to/scene
```

---

## Advanced Usage

### Custom Planner Parameters

Edit `run_bddl_framework.py`, modify `_get_planner_params()`:

```python
def _get_planner_params(self, planner: str, simplified: SimplifiedNavigationTask):
    params = {}

    if planner == 'milp':
        params['method'] = 'cvxpy'
        params['num_points'] = 100  # More points for smoother paths

    return params
```

### Add New Constraint Detection

Edit `navigation_task_simplifier.py`, modify `_extract_constraints()`:

```python
# Add new constraint type
if 'avoid' in description_lower:
    constraints.append(NavigationConstraint(
        constraint_type='avoidance',
        description='Avoidance constraint detected',
        waypoints_involved=[],
        severity='hard'
    ))
```

### Customize Planner Selection Logic

Edit `navigation_task_simplifier.py`, modify `recommend_planner()`:

```python
def recommend_planner(self, simplified_task: SimplifiedNavigationTask) -> str:
    # Custom logic
    if simplified_task.num_waypoints > 5:
        return 'milp'  # Always use MILP for many waypoints

    return 'astar'
```

---

## Performance Tips

### 1. Faster Batch Processing

```bash
# Process in quiet mode
python run_bddl_framework.py --all --quiet

# Limit tasks for testing
python run_bddl_framework.py --all --max-tasks 5
```

### 2. Optimize Planner Selection

- Use `--force-planner astar` for speed (may sacrifice optimality)
- Use `--force-planner milp` for quality (slower but optimal)

### 3. Parallel Processing

Modify script to use multiprocessing:

```python
from multiprocessing import Pool

def process_task_wrapper(args):
    return framework.process_single_task(args[0], args[1])

with Pool(4) as pool:
    results = pool.map(process_task_wrapper, task_args)
```

---

## Integration with Other Tools

### Export Paths for Visualization

```python
# Load results
import json
with open('framework_results.json') as f:
    data = json.load(f)

# Extract successful paths
for result in data['results']:
    if result['planning_success']:
        task_id = result['task_id']
        # Path data in result['simplified_task']['waypoints']
```

### Use in Python Scripts

```python
from run_bddl_framework import BDDLNavigationFramework

# Create framework
framework = BDDLNavigationFramework(
    scene_dir='/path/to/scene',
    verbose=True
)

# Process single task
result = framework.process_single_task(
    Path('task.json'),
    force_planner='milp'
)

# Check result
if result.planning_success:
    print(f"Success! Path length: {result.path_length}m")
```

---

## File Locations

```
bddl_integration/
├── run_bddl_framework.py              ← Main runner script
├── navigation_task_simplifier.py      ← Task simplification
├── unified_task_interface.py          ← Planning interface
├── semantic_location_mapper.py        ← Location resolution
└── planning_apis/                     ← Planner implementations
    ├── milp_planner.py
    ├── rrt_star.py
    └── prm.py
```

---

## Quick Reference

### Most Common Commands

```bash
# Single task, auto planner
python run_bddl_framework.py --task task.json

# All tasks, auto planner
python run_bddl_framework.py --all

# All tasks, force A*
python run_bddl_framework.py --all --force-planner astar

# First 10 tasks
python run_bddl_framework.py --all --max-tasks 10

# Quiet mode
python run_bddl_framework.py --all --quiet
```

### Output Files

- `framework_report.txt` - Human-readable report
- `framework_results.json` - Machine-readable results
- Custom: `--report custom.txt --json custom.json`

---

## Support

For issues or questions:
1. Check this guide
2. Review example output above
3. Check `FINAL_INTEGRATION_SUMMARY.md` for architecture details
4. Inspect task simplification: `python navigation_task_simplifier.py task.json`

---

**Last Updated**: 2025-10-30
**Framework Version**: 1.0 (Complete)
