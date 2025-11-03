# B1K-AUDR Integration - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Prerequisites

```bash
# Install dependencies
pip install numpy opencv-python pillow matplotlib openai

# Set OpenAI API key (for LLM-based planning)
export OPENAI_API_KEY="your-key-here"
```

### 2. Run Example

```bash
cd /home/bchoe7/B1K/audrere_style_integration/b1k_adapters

# Run simple demo (RECOMMENDED - higher success rate)
python example_usage_simple.py
```

**Expected output:**
```
B1K-AUDR SIMPLE DEMO
Finding navigable start/goal positions...
   Trying seed 102... ✓ Found! Distance: 5.04m
Environment created successfully
Running A* planner... ✗ FAILED (grid disconnected)
Running RRT planner... ✓ SUCCESS! Path length: 6.29m
✓✓✓ Demo succeeded! ✓✓✓
```

**What you get:**
- Creates planning environment from Beechwood scene
- Tries multiple seeds to find connected positions
- Runs both A* and RRT planners
- Saves visualization to `/tmp/b1k_simple_demo.png`

**Note:** RRT usually succeeds; A* may fail due to grid disconnection (this is normal!)

### 3. Run Tests

```bash
# Test all components
python test_b1k_integration.py /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int
```

**Tests:**
- ✓ Map parsing
- ✓ Object parsing
- ✓ Scene configuration
- ✓ Environment creation
- ✓ A* planner
- ✓ RRT planner
- ✓ Visualization

### 4. Run LLM-based Planning

```bash
# Let GPT-4 generate planning code
python run_b1k_llm_planner.py \
    --scene_dir /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int \
    --output_dir ./my_first_llm_planning \
    --num_trials 3
```

**Output directory contains:**
- `trial_XXXX_stage1_prompt.txt` - What we asked the LLM
- `trial_XXXX_stage1_response.txt` - Which algorithms LLM chose
- `trial_XXXX_r0_code.py` - Code the LLM generated
- `trial_XXXX_path.png` - Visualization of the result
- `summary.json` - Statistics (success rate, avg rounds, etc.)

---

## 📋 Common Commands

### Parse a Map

```bash
cd b1k_adapters
python b1k_map_parser.py /path/to/scene/layout/floor_trav_0.png
```

### Parse Objects

```bash
python b1k_object_parser.py /path/to/scene/json/scene_name_best.json
```

### Load a Scene

```bash
python b1k_scene_config.py /path/to/scene/directory
```

### Test Environment

```bash
python b1k_env.py /path/to/scene/directory
```

---

## 🐍 Python Quick Reference

### Basic Planning

```python
from b1k_env import create_b1k_planning_env
from b1k_planning_apis.astar import solve_sequence as solve_astar

# Create environment
env = create_b1k_planning_env(
    '/path/to/scene',
    random_start_goal=True,
    seed=42
)

# Run planner
path = solve_astar(env)

# Check result
result = env.evaluate(path)
print(f"Success: {result['success']}")

# Visualize
import matplotlib.pyplot as plt
env.visualization(path)
plt.savefig('my_path.png')
```

### Custom Start/Goal

```python
env = create_b1k_planning_env(
    '/path/to/scene',
    start_pos=(0.0, 0.0),
    goal_pos=(5.0, 5.0),
    seed=42
)
```

### Use RRT Instead of A*

```python
from b1k_planning_apis.rrt import solve_sequence as solve_rrt

path = solve_rrt(
    env,
    max_iterations=3000,
    step_size=0.5,
    goal_bias=0.1
)
```

---

## 🗂️ File Structure

```
b1k_adapters/
├── b1k_map_parser.py          # Extract obstacles from maps
├── b1k_object_parser.py       # Parse object positions
├── b1k_scene_config.py        # Combine map + objects
├── b1k_env.py                 # Environment API (AUDR-compatible)
├── b1k_api_descriptions.py    # API docs for LLM
├── b1k_planning_apis/         # Planning algorithms
│   ├── astar.py               # A* planner
│   ├── rrt.py                 # RRT planner
│   └── straight_line.py       # Baseline
├── run_b1k_llm_planner.py     # LLM orchestrator
├── test_b1k_integration.py    # Test suite
└── example_usage.py           # Examples
```

---

## 🎯 What to Try Next

### 1. Different Scenes

Try other B1K scenes:

```bash
# List available scenes
ls /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/

# Run on different scene
python example_usage.py /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Ihlen_0_int
```

### 2. Different Start/Goal Positions

```python
# Navigate across the room
env = create_b1k_planning_env(
    scene_dir,
    start_pos=(-5.0, -5.0),
    goal_pos=(5.0, 5.0)
)
```

### 3. Compare Planners

```python
# Compare path lengths
astar_path = solve_astar(env)
rrt_path = solve_rrt(env)

astar_len = env.compute_path_length(astar_path)
rrt_len = env.compute_path_length(rrt_path)

print(f"A* length: {astar_len:.2f}m")
print(f"RRT length: {rrt_len:.2f}m")
```

### 4. Adjust Obstacle Representation

```python
# Use only map obstacles (ignore objects)
env = create_b1k_planning_env(
    scene_dir,
    include_map_obstacles=True,
    include_object_obstacles=False
)

# Or only object obstacles
env = create_b1k_planning_env(
    scene_dir,
    include_map_obstacles=False,
    include_object_obstacles=True
)
```

### 5. Run LLM with Different Settings

```bash
# More trials, more feedback rounds
python run_b1k_llm_planner.py \
    --scene_dir /path/to/scene \
    --num_trials 10 \
    --max_feedback 5 \
    --seed 123
```

---

## ❓ Troubleshooting

### "No module named 'b1k_map_parser'"

```bash
# Make sure you're in the right directory
cd /home/bchoe7/B1K/audrere_style_integration/b1k_adapters
```

### "Map file not found"

```bash
# Check scene structure
ls /path/to/scene/layout/
# Should contain: floor_trav_0.png

ls /path/to/scene/json/
# Should contain: scene_name_best.json
```

### "Start/goal not navigable"

This is normal with random sampling. The code will keep trying. If it persists:

```python
# Manually specify known-good positions
env = create_b1k_planning_env(
    scene_dir,
    start_pos=(0.0, 0.0),  # Scene center is usually free
    goal_pos=(2.0, 2.0)
)
```

### A* or RRT fails

- **A* fails:** Usually because no grid path exists (walls, disconnected regions)
- **RRT fails:** May need more iterations or smaller step size

```python
# Give RRT more iterations
path = solve_rrt(env, max_iterations=10000)
```

---

## 📚 More Information

- **Full Documentation:** `/home/bchoe7/B1K/audrere_style_integration/README.md`
- **AUDR Reference:** `/home/bchoe7/B1K/audrere_style_integration/context/`
- **B1K Navigation Docs:** `/home/bchoe7/B1K/docs/NAVIGATION_GUIDE.md`

---

## ✅ Quick Validation

Run this to make sure everything works:

```bash
cd /home/bchoe7/B1K/audrere_style_integration/b1k_adapters

# Should complete without errors
python example_usage.py

# Should show ~8/8 tests passing
python test_b1k_integration.py /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int
```

If both work, you're ready to go! 🎉

---

**Next:** See `README.md` for detailed documentation and advanced usage.
