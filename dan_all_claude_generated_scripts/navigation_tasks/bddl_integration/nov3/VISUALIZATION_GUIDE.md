# Enhanced Visualization Guide

**Date**: 2025-11-03
**Status**: ✅ Complete

---

## Overview

The framework now generates **informative diagnostic plots** for both successful and failed tasks, providing visual insights into the navigation planning process.

---

## Success Visualizations

When a task succeeds, a comprehensive visualization is created showing:

### Features

1. **Path Trajectory**
   - Red line showing the complete path
   - Direction arrows indicating travel direction
   - Smooth path visualization with proper scaling

2. **Waypoint Markers**
   - Cyan circles marking each waypoint location
   - Numbered labels (1, 2, 3...) showing visit order
   - Names of each waypoint displayed

3. **Start/Goal Indicators**
   - **Green circle**: Starting position
   - **Red star**: Goal/ending position
   - Clear visual differentiation

4. **Path Metrics**
   - **Path length** in meters
   - **Number of waypoints** in path
   - **APIs used** for planning

5. **Title Information**
   - Task ID and round number
   - All metrics displayed in title

### Example Filename
```
task_01_SUCCESS.png
```

### Visual Elements
```
┌─────────────────────────────────────────────────────────┐
│ Task 1: SUCCESS (Round 1)                               │
│ Length: 45.32m  Waypoints: 602  APIs: astar            │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  [Binary Map - Gray scale floor plan]                   │
│                                                          │
│    ●───→ (1. refrigerator)                             │
│     ╲                                                    │
│      ╲──→                                               │
│         ╲   ● (2. kitchen)                              │
│          ╲ /                                            │
│           ●─────→                                        │
│            ╲                                             │
│             ●──→ (3. coffee_table)                       │
│              ╲                                           │
│               ★ (4. living_room) [GOAL]                 │
│                                                          │
│  Legend:                                                 │
│  ● Start   ★ Goal   ─→ Path with direction             │
│  ● Waypoints (numbered)                                  │
└─────────────────────────────────────────────────────────┘
```

---

## Failure Visualizations

When a task fails, diagnostic plots show exactly where and why:

### Failure Types and Visualizations

#### 1. Waypoint Resolution Failure

**Filename**: `task_XX_FAILED_waypoint_resolution.png`

**Shows**:
- ✓ **Green markers**: Successfully resolved waypoints
- ✗ **Red X markers**: Failed waypoints (with labels)
- **Error box**: Explains which waypoints couldn't be found
- **Stage**: "TASK FAILED at Waypoint Resolution"

**Example**:
```
┌─────────────────────────────────────────────────────────┐
│ TASK FAILED at Waypoint Resolution                      │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────┐              │
│  │ FAILURE: Waypoint Resolution         │              │
│  │                                       │              │
│  │ Could not resolve waypoints:         │              │
│  │ {'nonexistent_object'}                │              │
│  └──────────────────────────────────────┘              │
│                                                          │
│  [Map]                                                   │
│    ✓ refrigerator (resolved)                            │
│    ✓ kitchen (resolved)                                 │
│    ✓ coffee_table (resolved)                            │
│                                                          │
│  ✗ nonexistent_object   ✗ another_missing               │
│     (unresolved)           (unresolved)                 │
└─────────────────────────────────────────────────────────┘
```

---

#### 2. API Selection Failure

**Filename**: `task_XX_FAILED_api_selection.png`

**Shows**:
- All resolved waypoints marked on map
- **Error box**: Explains API selection issue (usually quota errors)
- **Stage**: "TASK FAILED at API Selection"
- Colored border: Purple for API selection failures

**Example**:
```
┌─────────────────────────────────────────────────────────┐
│ TASK FAILED at API Selection                            │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────┐              │
│  │ FAILURE: API Selection               │              │
│  │                                       │              │
│  │ Failed to select APIs                │              │
│  │ Check Stage 1 prompt and response    │              │
│  │ for details.                          │              │
│  └──────────────────────────────────────┘              │
│                                                          │
│  [Map with all waypoints marked]                        │
└─────────────────────────────────────────────────────────┘
```

---

#### 3. Code Execution Failure

**Filename**: `task_XX_FAILED_execution.png`

**Shows**:
- All resolved waypoints on map
- **Error box**: Shows last 3 error messages
- **Round information**: How many rounds attempted
- **Stage**: "TASK FAILED at Code Execution"
- Colored border: Red for execution failures

**Example**:
```
┌─────────────────────────────────────────────────────────┐
│ TASK FAILED at Code Execution                           │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────┐              │
│  │ FAILURE: Code Execution              │              │
│  │                                       │              │
│  │ Failed after 3 rounds.               │              │
│  │                                       │              │
│  │ Last errors:                          │              │
│  │ Round 1: NameError: name 'solve_     │              │
│  │ astar' not defined                    │              │
│  │ Round 2: TypeError: unsupported      │              │
│  │ operand type(s)...                    │              │
│  │ Round 3: ValueError: path shape...   │              │
│  └──────────────────────────────────────┘              │
│                                                          │
│  [Map with waypoints]                                    │
└─────────────────────────────────────────────────────────┘
```

---

## Stage Colors

Each failure stage has a distinct border color:

| Stage | Color | Meaning |
|-------|-------|---------|
| Waypoint Resolution | Orange | Couldn't find object/room in scene |
| API Selection | Purple | LLM API call failed (quota, parsing) |
| Code Generation | Blue | LLM couldn't generate valid code |
| Code Execution | Red | Generated code had runtime errors |

---

## Output Files

### Success
```
expanded_test_results/
├── task_01_SUCCESS.png              # Final success visualization
├── task_01_stage1_prompt.txt        # Stage 1 prompt
├── task_01_stage1_response.txt      # GPT-4 API selection
├── task_01_r0_code.py                # Generated code
└── task_01_r0_prompt.txt             # Stage 2 prompt
```

### Failure
```
expanded_test_results/
├── task_05_FAILED_waypoint_resolution.png   # If waypoint not found
├── task_07_FAILED_api_selection.png         # If API call failed
├── task_09_FAILED_execution.png             # If code failed
├── task_XX_stage1_prompt.txt                # (if reached Stage 1)
├── task_XX_stage1_response.txt              # (if reached Stage 1)
├── task_XX_r0_code.py                       # (if code was generated)
└── ...
```

---

## Interpreting Visualizations

### Success Indicators

✅ **Path is smooth and continuous**
   - Good: Path follows navigable areas
   - Issue: Sharp corners may indicate grid artifacts

✅ **Waypoints visited in order**
   - Check numbered labels match expected sequence
   - For TSP tasks, order should be optimized

✅ **Reasonable path length**
   - Compare with straight-line distance
   - Typical overhead: 20-50% for obstacle avoidance

### Failure Diagnosis

❌ **Waypoint Resolution Failure**
   - **Check**: Object names in task description
   - **Fix**: Verify object exists in `scene_annotation.json`
   - **Fix**: Check for typos or synonyms

❌ **API Selection Failure**
   - **Check**: OpenAI API quota
   - **Check**: Stage 1 response file for parsing errors
   - **Fix**: Add credits or wait for quota reset

❌ **Code Execution Failure**
   - **Check**: Generated code files (`task_XX_r0_code.py`)
   - **Check**: Import errors (missing planning API)
   - **Check**: Logic errors in orchestration
   - **Note**: Framework attempts 3 revision rounds automatically

---

## Visualization API

### Enhanced Success Visualization

```python
env.visualize_path(
    path,                              # (N, 2) numpy array
    save_path="path/to/image.png",
    waypoint_positions=waypoints_dict,  # {'name': (x, y)}
    title="Task 1: SUCCESS",
    show_waypoint_labels=True,
    path_info={                         # Metrics to display
        'path_length': 45.32,
        'waypoints': 602,
        'apis': ['astar', 'rrt']
    }
)
```

### Failure Diagnostic Visualization

```python
env.visualize_failure(
    save_path="path/to/failure.png",
    waypoint_positions=resolved_dict,    # Successfully resolved
    failed_waypoints=['obj1', 'obj2'],  # Failed to resolve
    error_stage="Code Execution",        # Stage name
    error_message="Detailed error..."    # Error description
)
```

---

## Tips for Analysis

### 1. Quick Triage
```bash
# Count successes vs failures
ls expanded_test_results/*SUCCESS.png | wc -l
ls expanded_test_results/*FAILED*.png | wc -l

# See which stage most failures occur
ls expanded_test_results/*FAILED_*.png | sed 's/.*FAILED_//' | sed 's/.png//' | sort | uniq -c
```

### 2. Visual Inspection
- Open all images in a viewer for quick scanning
- Look for patterns in failure modes
- Check if path quality improves with RRT* vs A*

### 3. Debugging Workflow
```
1. Look at visualization
2. Identify failure stage (color + filename)
3. Read corresponding log files
4. Fix root cause:
   - Waypoint → Update scene annotation
   - API Selection → Check quota / add credits
   - Execution → Review generated code
```

---

## Examples

### Successful TSP + A* Task
```
Task 7: Collect all papers
- Waypoints: paper_1, paper_2, paper_3, recycling_bin
- APIs: milp_tsp, astar
- Visualization shows:
  • Optimal collection order (TSP optimization)
  • Smooth A* paths between waypoints
  • Total path length: 38.5m
```

### Failed Execution (RRT Import Error)
```
Task 4: Hierarchical navigation
- Waypoints: bedroom, nightstand
- Selected APIs: astar, rrt
- Failure: ImportError in generated code
- Visualization shows:
  • All waypoints resolved correctly
  • Error: "cannot import name 'solve_rrt'"
  • Fix: Check RRT API implementation
```

---

## Summary

| Feature | Filename Pattern | Information Shown |
|---------|-----------------|-------------------|
| Success | `task_XX_SUCCESS.png` | Path, waypoints, metrics, APIs |
| Waypoint Fail | `task_XX_FAILED_waypoint_resolution.png` | Resolved vs unresolved waypoints |
| API Fail | `task_XX_FAILED_api_selection.png` | Quota/parsing errors |
| Execution Fail | `task_XX_FAILED_execution.png` | Error messages, retry rounds |

**All visualizations**: 14x14 inch figures, 150 DPI, saved as PNG

---

## Next Steps

1. Run tests: `python3 run_expanded_framework_tests.py --tasks 1 2 3`
2. Check output directory: `expanded_test_results/`
3. Review visualizations to understand successes and failures
4. Use diagnostic info to fix issues

🎨 **Happy Analyzing!**
