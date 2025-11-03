# Quick Start Guide - BDDL Navigation Framework

## ⚡ 5-Minute Setup

### 1. Verify Gurobi License

```bash
python test_milp_gurobi.py
```

Expected output: `✅ All tests passed! Ready to use MILP with Gurobi.`

### 2. Test Single Task

```bash
python run_bddl_framework.py \
  --task ../task_dataset/01_bringing_water/nl_description.json \
  --force-planner hybrid
```

### 3. Run Batch Test

```bash
python batch_test_framework.py --num-tasks 5 --planner hybrid
```

---

## 📋 Common Commands

### Single Task Planning

```bash
# With hybrid planner (recommended)
python run_bddl_framework.py --task PATH_TO_TASK.json --force-planner hybrid

# With pure MILP
python run_bddl_framework.py --task PATH_TO_TASK.json --force-planner milp

# With RRT only
python run_bddl_framework.py --task PATH_TO_TASK.json --force-planner rrt

# Quiet mode
python run_bddl_framework.py --task PATH_TO_TASK.json --quiet
```

### Batch Testing

```bash
# Test first N tasks
python batch_test_framework.py --num-tasks 5

# Test specific tasks
python batch_test_framework.py --task-list 1,3,5,7,9

# With custom output file
python batch_test_framework.py --num-tasks 10 --output results.json

# Different planner
python batch_test_framework.py --num-tasks 5 --planner rrt_star
```

---

## 🎯 Available Planners

| Planner | Best For | Pros | Cons |
|---------|----------|------|------|
| `hybrid` | ⭐ Multi-waypoint tasks | Handles ordering, guarantees waypoint visit | Slower (~10-20s) |
| `milp` | Constrained tasks | Fast (~1s), optimal | May not visit all waypoints |
| `astar` | Simple navigation | Fast (~2-5s), optimal | Requires connected regions |
| `rrt` | Complex environments | Handles narrow passages | Slower, non-optimal |
| `rrt_star` | Quality paths | Asymptotically optimal | Very slow |

**Recommendation**: Use `hybrid` for production tasks

---

## 🔍 Interpreting Results

### Success Output

```
✓ SUCCESS
  Time: 10.25s
  Path length: 12.34m
  Waypoints: 145
```

### Common Failures

**"Path collides with obstacles"**
- MILP used simplified obstacles, motion planner found collision
- Try: Reduce obstacle_margin or increase num_obstacles

**"RRT failed to find path within N iterations"**
- Regions may be disconnected
- Try: Increase max_iterations or check waypoint positions

**"Waypoint X not visited"**
- Path doesn't pass close enough to waypoint
- Try: Check approach position calculation

**"No path found from start to goal"**
- Start and goal in disconnected regions
- Try: Verify waypoints are navigable

---

## 🛠️ Troubleshooting

### Gurobi License Issues

```bash
# Check current hostid
hostid

# Check license file location
echo $GRB_LICENSE_FILE

# Test Gurobi
python test_milp_gurobi.py
```

**Fix**: Update `GRB_LICENSE_FILE` in `~/.bashrc`:
```bash
export GRB_LICENSE_FILE=/path/to/your/gurobi.lic
source ~/.bashrc
```

### Import Errors

```bash
# Check Python path
python -c "import sys; print('\n'.join(sys.path))"

# Install missing dependencies
pip install gurobipy numpy
```

### Scene Not Found

```bash
# Verify scene directory exists
ls /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int

# Check scene_config
python -c "from scene_loader import load_b1k_scene; \
           scene = load_b1k_scene('PATH_TO_SCENE'); \
           print(f'Loaded: {scene.scene_name}')"
```

---

## 📊 Performance Tuning

### For Faster Planning

```python
# Reduce MILP waypoints
params['num_points'] = 20  # Default: 30

# Reduce RRT iterations
params['max_iterations'] = 5000  # Default: 10000

# Skip LLM analysis
python run_bddl_framework.py --task TASK.json --no-llm
```

### For Better Quality

```python
# More MILP waypoints
params['num_points'] = 50

# More RRT iterations
params['max_iterations'] = 20000

# Smaller obstacle margin (tighter fit)
params['obstacle_margin'] = 0.1
```

### For Difficult Tasks

```python
# More obstacles in MILP
# In milp_planner_gurobi.py, change:
limited_obstacles = obstacles[:25]  # Was 15

# Increase approach search radius
# In unified_task_interface.py, change:
search_radius = 5.0  # Was 3.0
```

---

## 📂 Output Files

### Batch Test Results

```json
{
  "summary": {
    "total_tasks": 5,
    "successful": 2,
    "success_rate": "40.0%",
    "total_time": "25.5s",
    "avg_time_per_task": "5.1s"
  },
  "results": [
    {
      "task_id": "01_bringing_water",
      "success": true,
      "path_length": 12.34,
      "planning_time": 10.25
    },
    ...
  ]
}
```

---

## 🎓 Key Concepts

### Waypoint Types

- **Rooms**: "kitchen", "bedroom" → Use scene median
- **Objects**: "refrigerator", "table" → Find approach position
- **Confidence**: < 0.5 = low quality, may skip

### Planning Stages

1. **Parsing**: BDDL → NavigationTask
2. **Mapping**: Semantic names → 2D coordinates
3. **Approach**: Object positions → Navigable positions
4. **Planning**: Coordinates → Path
5. **Validation**: Check success criteria

### Path Representation

- **Format**: NumPy array `[N, 2]`
- **Units**: Meters
- **Frame**: World coordinates (scene-relative)
- **Typical N**: 50-200 waypoints

---

## 🚨 Common Pitfalls

❌ **Don't**: Plan directly to object centers
✅ **Do**: Use approach positions (automatic in framework)

❌ **Don't**: Use MILP with > 30 obstacles
✅ **Do**: Use smart obstacle selection (automatic)

❌ **Don't**: Assume all scenes are fully connected
✅ **Do**: Check waypoint navigability and handle failures

❌ **Don't**: Ignore low-confidence waypoints
✅ **Do**: Check confidence scores, skip if needed

---

## 📞 Getting Help

1. **Read the docs**: `ARCHITECTURE_DIAGRAM.md`, `IMPLEMENTATION_SUMMARY.md`
2. **Check examples**: Look at batch test output
3. **Enable verbose**: Add `--verbose` flag
4. **Test components**: Run individual test scripts

---

*Quick Start Guide v1.0 - October 31, 2025*
