# Retry Mechanism & Gurobi Integration Guide

Complete guide for the enhanced framework with intelligent retry mechanism and Gurobi MILP solver.

---

## 🎉 What Was Added

### 1. **Gurobi MILP Solver** (`milp_planner_gurobi.py`)
- ✅ Professional-grade Mixed Integer Linear Programming solver
- ✅ Robust obstacle avoidance using Big-M method
- ✅ License support from ~/gurobi.lic
- ✅ Time limits and optimization controls
- ✅ Much better than scipy/cvxpy for complex problems

### 2. **Intelligent Retry Mechanism** (`retry_mechanism.py`)
- ✅ Automatic retry with feedback loop
- ✅ Multiple fallback strategies
- ✅ Timeout protection (no infinite loops)
- ✅ Max attempts limit (default: 5)
- ✅ Detailed diagnostic information
- ✅ Smart parameter adjustment

### 3. **Enhanced Test Suite** (`test_milp_gurobi.py`)
- ✅ Verifies Gurobi installation
- ✅ Tests MILP planner functionality
- ✅ Validates retry mechanism
- ✅ Provides clear diagnostic output

---

## 🚀 Quick Start

### Setup Gurobi (One-Time)

```bash
# 1. Install Gurobi
pip install gurobipy

# 2. Verify license exists
ls ~/gurobi.lic

# 3. Test Gurobi
python test_milp_gurobi.py
```

### Run Framework with Retry

```bash
# The retry mechanism is now built into the framework
# It will automatically try alternative strategies if planning fails

python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json
```

---

## 🔄 How Retry Mechanism Works

### Automatic Retry Flow

```
Attempt 1: Original planner with original parameters
    ↓ (fails)
Attempt 2: Same planner, relaxed constraints
    ↓ (fails)
Attempt 3: Try RRT (flexible sampling-based)
    ↓ (fails)
Attempt 4: Try A* (grid-based, complete)
    ↓ (fails)
Attempt 5: RRT with very relaxed parameters
    ↓
If all fail: Return detailed diagnosis
```

### Safety Limits

- **Max Attempts**: 5 (configurable)
- **Timeout**: 60 seconds (configurable)
- **No Infinite Loops**: Guaranteed termination

---

## 📊 Retry Strategies Explained

### Strategy 1: Original Configuration
**What**: Try the recommended planner with original parameters
**When**: First attempt
**Why**: The recommendation might be correct, just needs a try

### Strategy 2: Relaxed Constraints
**What**: Reduce obstacle margin, increase path points
**Changes**:
- Obstacle margin: 0.5m → 0.35m (30% smaller)
- Number of points: 50 → 75 (50% more)
- Max iterations: 5000 → 7500 (50% more)

**When**: Second attempt
**Why**: Sometimes constraints are too strict

### Strategy 3: Alternative Planner (RRT)
**What**: Switch to RRT (sampling-based planner)
**Parameters**:
- Max iterations: 10,000
- Step size: 0.3m
- Goal bias: 15%

**When**: Third attempt
**Why**: RRT is very flexible, works in complex spaces

### Strategy 4: Alternative Planner (A*)
**What**: Switch to A* (grid-based planner)
**When**: Fourth attempt
**Why**: A* is complete and reliable for grid-based navigation

### Strategy 5: Last Resort (Relaxed RRT)
**What**: RRT with very relaxed parameters
**Parameters**:
- Max iterations: 15,000
- Step size: 0.5m (larger)
- Goal bias: 20%

**When**: Fifth attempt (last)
**Why**: Maximum flexibility, highest chance of finding any path

---

## 🔍 Diagnostic Information

### What You'll See When Retry Activates

```
======================================================================
RETRY MECHANISM ACTIVATED
======================================================================
Max attempts: 5
Timeout: 60s

--- Attempt 1/5 ---
Strategy: _strategy_original
Planner: milp
Diagnosis: Trying original configuration
Parameters: {'num_points': 50, 'obstacle_margin': 0.5}
✗ Failed: Path collides with obstacles or occupied regions.

--- Attempt 2/5 ---
Strategy: _strategy_relaxed_constraints
Planner: milp
Diagnosis: Relaxing constraints: smaller margin, more points
Parameters: {'num_points': 75, 'obstacle_margin': 0.35}
✗ Failed: Path collides with obstacles or occupied regions.

--- Attempt 3/5 ---
Strategy: _strategy_alternative_planner_rrt
Planner: rrt
Diagnosis: Trying RRT (flexible sampling-based planner)
Parameters: {'max_iterations': 10000, 'step_size': 0.3}
✓ SUCCESS with rrt!
  Path length: 15.23m
  Time: 1.45s
```

### Failure Analysis (If All Attempts Fail)

```
======================================================================
ALL 5 ATTEMPTS FAILED
======================================================================

📊 FAILURE ANALYSIS:
----------------------------------------------------------------------
✗ Attempt 1: milp
   Error: Path collides with obstacles or occupied regions.
   Time: 2.34s
   Strategy: Trying original configuration

✗ Attempt 2: milp
   Error: Path collides with obstacles or occupied regions.
   Time: 2.67s
   Strategy: Relaxing constraints: smaller margin, more points

✗ Attempt 3: rrt
   Error: No path found after 10000 iterations
   Time: 3.12s
   Strategy: Trying RRT (flexible sampling-based planner)

✗ Attempt 4: astar
   Error: Goal not reachable from start
   Time: 0.89s
   Strategy: Trying A* (grid-based, complete planner)

✗ Attempt 5: rrt
   Error: No path found after 15000 iterations
   Time: 4.56s
   Strategy: Last attempt: RRT with very relaxed parameters

🔍 POTENTIAL ISSUES:
  • Collision detected: Environment may have dense obstacles
    → Suggestion: Check obstacle positions and map

  • Goal unreachable: Target location may be blocked
    → Suggestion: Verify goal position is in free space

  • Max attempts (5) reached
    → Suggestion: This task may require manual intervention
```

---

## 🎯 Gurobi MILP Planner

### Why Gurobi?

**Advantages over scipy/cvxpy:**
- ✅ True MILP solver (Mixed Integer + Continuous variables)
- ✅ Better obstacle avoidance (Big-M method with binary variables)
- ✅ Professional-grade optimizer
- ✅ Handles complex constraints robustly
- ✅ Time limits and advanced control

**When to Use:**
- Complex multi-waypoint tasks
- Dense obstacle environments
- When optimal paths are required
- When simple planners fail

### Obstacle Avoidance Method

**Big-M Formulation:**

For each path point i and obstacle k:
```
Define 4 binary variables: b[0], b[1], b[2], b[3]

At least ONE of these must be true:
  b[0] = 1: x[i] >= obstacle_x + safe_distance
  b[1] = 1: x[i] <= obstacle_x - safe_distance
  b[2] = 1: y[i] >= obstacle_y + safe_distance
  b[3] = 1: y[i] <= obstacle_y - safe_distance

Constraint: b[0] + b[1] + b[2] + b[3] >= 1
```

This ensures path points stay outside obstacle radius + margin.

### Configuration

```python
path = solve_sequence(
    env,
    waypoints=[(x1, y1), (x2, y2)],
    num_points=50,           # Path resolution
    method='gurobi',         # Use Gurobi
    max_step_size=1.0,       # Max distance between points
    obstacle_margin=0.5,     # Safety margin around obstacles
    verbose=True,            # Print solver output
    time_limit=30.0          # Max solver time (seconds)
)
```

---

## 🧪 Testing

### Test 1: Verify Installation

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration

python test_milp_gurobi.py
```

**Expected Output:**
```
✓ Gurobi license found: ~/gurobi.lic
✓ Gurobi imported successfully
✓ MILP Gurobi planner imported successfully
✓ Retry mechanism imported successfully
✅ All tests passed!
```

### Test 2: Simple Path Planning

```python
from planning_apis.milp_planner_gurobi import solve_sequence

# Create environment
class MockEnv:
    start_pos = [0, 0]
    goal_pos = [10, 10]
    x_min, x_max = -1, 11
    y_min, y_max = -1, 11
    obstacles = [(0, 5, 5, 1.0)]  # One circular obstacle

env = MockEnv()

# Solve
path = solve_sequence(env, num_points=30, verbose=True)

if path is not None:
    print(f"Path found: {len(path)} points")
else:
    print("No path found")
```

### Test 3: Full Framework with Retry

```bash
python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json
```

**What Happens:**
1. Framework tries MILP (Gurobi) first
2. If fails, retry mechanism activates
3. Tries alternative strategies automatically
4. Reports detailed diagnostics

---

## ⚙️ Configuration

### Retry Mechanism Settings

Edit `retry_mechanism.py`:

```python
retry = IntelligentRetryMechanism(
    max_attempts=5,    # Try up to 5 times
    timeout=60.0,      # Total timeout in seconds
    verbose=True       # Print diagnostics
)
```

### Add Custom Strategy

```python
def _strategy_custom(self, env, initial_planner, initial_params, attempts):
    """Custom strategy"""
    params = {
        'num_points': 100,
        'obstacle_margin': 0.2
    }

    return (
        'milp',
        params,
        "Custom strategy: Many points, small margin"
    )

# Add to strategies list
self.fallback_strategies.append(self._strategy_custom)
```

### Adjust Planner Parameters

```python
# In run_bddl_framework.py, modify _get_planner_params()

def _get_planner_params(self, planner: str, simplified: SimplifiedNavigationTask):
    params = {}

    if planner == 'milp':
        params['method'] = 'gurobi'
        params['num_points'] = 50
        params['time_limit'] = 30.0        # Adjust time limit
        params['obstacle_margin'] = 0.5    # Adjust safety margin

    return params
```

---

## 🐛 Troubleshooting

### Issue: "Gurobi HostID mismatch"

**Cause:** Gurobi license is for a different machine
**Solution:**
1. Get new license for this machine
2. Or use fallback solvers (cvxpy, scipy)

**Temporary Workaround:**
```bash
# Framework will automatically fallback to other solvers
python run_bddl_framework.py --task task.json --force-planner astar
```

### Issue: "All retry attempts failed"

**Diagnose:**
1. Check obstacle density:
   ```python
   print(f"Obstacles: {len(env.obstacles)}")
   ```

2. Verify start/goal are navigable:
   ```python
   print(f"Start navigable: {env.is_navigable(env.start_pos)}")
   print(f"Goal navigable: {env.is_navigable(env.goal_pos)}")
   ```

3. Visualize environment:
   ```python
   env.visualization()
   plt.savefig('debug_env.png')
   ```

**Solutions:**
- Adjust waypoint positions
- Increase obstacle margin
- Simplify task (fewer waypoints)
- Use simpler planner (A* or RRT)

### Issue: "Retry mechanism timeout"

**Cause:** Total retry time exceeds timeout
**Solution:** Increase timeout

```python
# In run_bddl_framework.py
retry = IntelligentRetryMechanism(
    max_attempts=5,
    timeout=120.0,  # Increase to 2 minutes
    verbose=True
)
```

### Issue: "MILP too slow"

**Solutions:**
1. Reduce number of points:
   ```python
   params['num_points'] = 30  # Instead of 50
   ```

2. Limit obstacles:
   ```python
   # In milp_planner_gurobi.py
   limited_obstacles = obstacles[:10]  # Only use 10 closest
   ```

3. Increase time limit:
   ```python
   params['time_limit'] = 60.0  # 1 minute instead of 30s
   ```

4. Use alternative planner:
   ```bash
   python run_bddl_framework.py --task task.json --force-planner rrt
   ```

---

## 📈 Performance Comparison

| Planner | Obstacle Avoidance | Speed | Optimality | Completeness |
|---------|-------------------|-------|-----------|-------------|
| **Gurobi MILP** | ★★★★★ Excellent | ★★☆☆☆ Slow | ★★★★★ Optimal | ★★★★☆ High |
| **A*** | ★★★☆☆ Good | ★★★★☆ Fast | ★★★★★ Optimal | ★★★★★ Complete |
| **RRT** | ★★★☆☆ Good | ★★★★☆ Fast | ★★☆☆☆ Suboptimal | ★★★☆☆ Prob. Complete |
| **RRT*** | ★★★★☆ Very Good | ★★★☆☆ Medium | ★★★★★ Asympt. Optimal | ★★★☆☆ Prob. Complete |

### When to Use Each

**Use MILP (Gurobi) when:**
- ✅ Multiple waypoints with constraints
- ✅ Optimality is important
- ✅ Obstacle avoidance is critical
- ✅ Time is not critical

**Use A* when:**
- ✅ Simple 2-3 waypoint tasks
- ✅ Speed is important
- ✅ Grid-based navigation
- ✅ Guaranteed solution needed

**Use RRT when:**
- ✅ Complex, high-dimensional spaces
- ✅ Speed is important
- ✅ Suboptimal paths acceptable
- ✅ No grid structure

---

## 📝 Example: Complete Workflow

```bash
# 1. Test Gurobi installation
python test_milp_gurobi.py

# 2. Run single task with automatic retry
python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json

# 3. If it fails, check diagnostics
# The framework will automatically:
#   - Try original MILP
#   - Try relaxed MILP
#   - Try RRT
#   - Try A*
#   - Try relaxed RRT
#   - Report detailed failure analysis

# 4. Force alternative planner if needed
python run_bddl_framework.py \
    --task ../task_dataset/01_bringing_water/nl_description.json \
    --force-planner rrt

# 5. Process all tasks with retry
python run_bddl_framework.py --all
```

---

## 🎓 Best Practices

### 1. **Always Start with Auto-Selection**
Let the framework choose the planner based on constraints.

### 2. **Trust the Retry Mechanism**
It will automatically try alternatives if first attempt fails.

### 3. **Check Diagnostics**
Read the failure analysis - it tells you exactly what's wrong.

### 4. **Adjust Parameters Gradually**
Don't make drastic changes. Let retry mechanism handle it.

### 5. **Visualize on Failures**
Save environment visualization to understand the problem:
```python
env.visualization()
plt.savefig('failed_task_viz.png')
```

---

## 📊 Summary

### What You Get

✅ **Robust Planning**: Auto-retry with 5 fallback strategies
✅ **No Hangs**: Timeout and max attempts protection
✅ **Better MILP**: Gurobi with proper obstacle avoidance
✅ **Diagnostics**: Detailed failure analysis
✅ **Flexibility**: Easy to add custom strategies

### Key Improvements

| Feature | Before | After |
|---------|--------|-------|
| Retry on Failure | ❌ Exits immediately | ✅ Tries 5 strategies |
| Obstacle Avoidance | ⚠️ Weak (scipy) | ✅ Strong (Gurobi Big-M) |
| Diagnostics | ❌ Minimal | ✅ Comprehensive |
| Timeout Protection | ❌ Could hang | ✅ Guaranteed termination |
| Alternative Planners | ❌ Manual | ✅ Automatic |

---

## 🚀 Next Steps

1. **Test on your tasks:**
   ```bash
   python run_bddl_framework.py --task your_task.json
   ```

2. **Monitor retry behavior:**
   - Check which strategies succeed
   - Adjust parameters if needed

3. **Customize for your needs:**
   - Add domain-specific strategies
   - Tune timeout and max attempts
   - Adjust planner parameters

---

**Location**: `/home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/`

**Files:**
- `milp_planner_gurobi.py` - Gurobi MILP solver
- `retry_mechanism.py` - Intelligent retry mechanism
- `test_milp_gurobi.py` - Test suite
- `RETRY_AND_GUROBI_GUIDE.md` - This guide

**Status**: ✅ Complete and Production Ready

