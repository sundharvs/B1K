## B1K-AUDR Integration: LLM-based Path Planning for Behavior-1K

This integration adapts the AUDR (Automatic Design and Realization) framework's LLM-based planning approach for the Behavior-1K dataset.

### Overview

**AUDR Approach:**
- Uses LLMs to select appropriate planning/control algorithms
- Generates "glue code" to connect algorithms with environment
- Provides multi-round feedback for error correction
- Achieves 100% success rate with ~1.4 rounds per task

**B1K Integration:**
- Extracts obstacle and map information from B1K's binary traversability maps
- Converts 3D object positions to 2D navigation-relevant data
- Provides AUDR-compatible environment API
- Implements planning algorithms (A*, RRT) for B1K environments

---

### Directory Structure

```
audrere_style_integration/
├── README.md                          # This file
├── context/                           # AUDR reference materials
│   ├── DELIVERABLES_SUMMARY.md
│   ├── run_llm_test.py               # Original AUDR orchestrator
│   └── ...
└── b1k_adapters/                     # B1K integration components
    ├── b1k_map_parser.py             # Extract obstacles from traversability maps
    ├── b1k_object_parser.py          # Parse object positions from JSON
    ├── b1k_scene_config.py           # Unified scene representation
    ├── b1k_env.py                    # AUDR-compatible environment API
    ├── b1k_api_descriptions.py       # Planning API documentation for LLM
    ├── b1k_planning_apis/            # Planning algorithm implementations
    │   ├── astar.py                  # A* grid-based planner
    │   ├── rrt.py                    # RRT sampling-based planner
    │   └── straight_line.py          # Baseline planner
    ├── run_b1k_llm_planner.py        # LLM orchestrator for B1K
    └── test_b1k_integration.py       # Test suite
```

---

### Installation

**Dependencies:**
```bash
pip install numpy opencv-python pillow matplotlib openai
```

**Environment Setup:**
```bash
export OPENAI_API_KEY="your-openai-api-key"
```

---

### Quick Start

#### 1. Test the Integration

Run the test suite to verify all components work:

```bash
cd /home/bchoe7/B1K/audrere_style_integration/b1k_adapters

python test_b1k_integration.py /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int
```

This will test:
- Map parsing
- Object parsing
- Scene configuration
- Environment creation
- A* planner
- RRT planner
- Visualization

#### 2. Run LLM-based Planning

Use the LLM to generate planning code:

```bash
python run_b1k_llm_planner.py \
    --scene_dir /home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int \
    --output_dir ./outputs/beechwood_test \
    --num_trials 5 \
    --seed 42
```

**Options:**
- `--scene_dir`: Path to B1K scene directory
- `--output_dir`: Where to save results
- `--num_trials`: Number of planning trials
- `--seed`: Random seed
- `--max_feedback`: Maximum feedback rounds (default: 3)
- `--two_stage`: Use two-stage prompting (default: True)
- `--floor`: Floor number (default: 0)

**Output:**
- `trial_XXXX_stage1_prompt.txt`: API selection prompt
- `trial_XXXX_stage1_response.txt`: LLM's API selection
- `trial_XXXX_r0_prompt.txt`: Code generation prompt
- `trial_XXXX_r0_response.txt`: LLM's generated code
- `trial_XXXX_r0_code.py`: Extracted Python code
- `trial_XXXX_rN_*`: Feedback rounds (if needed)
- `trial_XXXX_results.json`: Execution results
- `trial_XXXX_path.png`: Path visualization
- `summary.json`: Aggregated statistics

---

### Usage Examples

#### Example 1: Create Environment and Test Manually

```python
from b1k_env import create_b1k_planning_env
from b1k_planning_apis.astar import solve_sequence as solve_astar

# Create environment
env = create_b1k_planning_env(
    scene_dir='/path/to/scene',
    random_start_goal=True,
    seed=42,
    include_object_obstacles=True,
    furniture_only=True
)

# Print task description
print(env.description)

# Run A* planner
path = solve_astar(env)

# Evaluate
result = env.evaluate(path)
print(f"Success: {result['success']}")
print(f"Path length: {result.get('path_length', 'N/A')}")

# Visualize
import matplotlib.pyplot as plt
env.visualization(path)
plt.show()
```

#### Example 2: Parse Map Information

```python
from b1k_map_parser import parse_b1k_map

map_info = parse_b1k_map(
    '/path/to/scene/layout/floor_trav_0.png',
    method='circles',
    min_obstacle_area=100
)

print(f"Map bounds: x=[{map_info.x_min}, {map_info.x_max}], "
      f"y=[{map_info.y_min}, {map_info.y_max}]")
print(f"Obstacles: {len(map_info.obstacles_audr_format)}")
print(f"First 3 obstacles: {map_info.obstacles_audr_format[:3]}")
```

#### Example 3: Parse Object Positions

```python
from b1k_object_parser import parse_b1k_objects

scene_data = parse_b1k_objects('/path/to/scene/json/scene_best.json')

print(f"Total objects: {len(scene_data.objects)}")
print(f"Categories: {scene_data.categories}")

# Get all chairs
chairs = [obj for obj in scene_data.objects if obj.category == 'chair']
print(f"Found {len(chairs)} chairs")

# Get furniture obstacles
from b1k_object_parser import get_furniture_obstacles
obstacles = get_furniture_obstacles(scene_data)
print(f"Furniture obstacles: {len(obstacles)}")
```

#### Example 4: Custom Task Creation

```python
from b1k_scene_config import load_b1k_scene, create_task_from_scene
from b1k_env import B1KPlanningEnv

# Load scene
scene_config = load_b1k_scene('/path/to/scene')

# Create custom task
task = create_task_from_scene(
    scene_config,
    start_pos=(0.0, 0.0),
    goal_pos=(5.0, 5.0)
)

# Create environment
env = B1KPlanningEnv(
    scene_config=scene_config,
    start_pos=task['start_pos'],
    goal_pos=task['goal_pos']
)
```

---

### Components Reference

#### 1. Map Parser (`b1k_map_parser.py`)

**Purpose:** Extract obstacle information from binary traversability maps.

**Key Classes:**
- `B1KMapParser`: Main parser class
- `MapInfo`: Container for extracted data

**Methods:**
- `parse_b1k_map(map_path, method='circles')`: Parse map and extract obstacles
  - `method='circles'`: Fit circles to connected components
  - `method='grid'`: Sample on regular grid

**Obstacle Format (AUDR-compatible):**
```python
(type, x, y, radius)
# type=0: circle
# type=1: square (side = sqrt(2) * radius)
```

#### 2. Object Parser (`b1k_object_parser.py`)

**Purpose:** Extract object positions and metadata from scene JSON files.

**Key Classes:**
- `B1KObjectParser`: Parser for JSON files
- `ObjectInfo`: Container for single object
- `SceneObjectData`: Container for all objects in scene

**Methods:**
- `parse_b1k_objects(json_path, filter_categories=None)`: Parse all objects
- `get_furniture_obstacles(scene_data)`: Convert furniture to obstacles

#### 3. Scene Config (`b1k_scene_config.py`)

**Purpose:** Combine map + object data into unified representation.

**Key Classes:**
- `B1KSceneConfig`: Unified scene data
- `B1KSceneConfigBuilder`: Builder for scene configs

**Methods:**
- `load_b1k_scene(scene_dir, floor=0, **kwargs)`: Load complete scene
- `create_task_from_scene(scene_config, start_pos, goal_pos)`: Create planning task

#### 4. Environment API (`b1k_env.py`)

**Purpose:** AUDR-compatible environment interface.

**Key Classes:**
- `B1KPlanningEnv`: Main environment class

**Attributes (AUDR-compatible):**
- `obstacles`: List of (type, x, y, radius)
- `start_pos`, `goal_pos`: Task specification
- `x_min`, `x_max`, `y_min`, `y_max`: Map bounds
- `description`: Text description for LLM prompts

**Methods:**
- `is_navigable(pos)`: Check if position is free
- `check_path_collision(path)`: Validate path
- `evaluate(solution)`: Evaluate planning solution
- `visualization(path)`: Visualize environment and path

#### 5. Planning APIs (`b1k_planning_apis/`)

**Available Planners:**
- `astar.py`: A* grid-based search
- `rrt.py`: RRT sampling-based planning
- `straight_line.py`: Baseline (start → goal)

**Interface:**
```python
def solve_sequence(env) -> np.ndarray:
    """
    Args:
        env: B1KPlanningEnv instance

    Returns:
        path: (N, 2) numpy array of waypoints
    """
```

**Usage:**
```python
from b1k_planning_apis.astar import solve_sequence as solve_astar
path = solve_astar(env)
```

#### 6. LLM Orchestrator (`run_b1k_llm_planner.py`)

**Purpose:** Coordinate LLM-based planning with feedback.

**Workflow:**
1. **Stage 1 (optional):** LLM selects appropriate planning API(s)
2. **Stage 2:** LLM generates code using selected APIs
3. **Execution:** Run generated code
4. **Evaluation:** Check if path is valid
5. **Feedback:** If failed, provide error info and retry

**Key Functions:**
- `run_llm_planning(env, output_dir, trial_idx, client, ...)`: Single trial
- `parse_to_code(response, filepath)`: Extract code from LLM response
- `call_llm_api(client, prompt, seed, ...)`: Query LLM

---

### Key Differences: AUDR vs B1K

| Aspect | AUDR | B1K Integration |
|--------|------|-----------------|
| **Map Format** | Simple bounds (x_min, x_max, y_min, y_max) | Binary PNG images (1862×1862 pixels) |
| **Obstacles** | Explicit list: `(type, x, y, r)` | Extracted from traversability map + objects |
| **Objects** | Not used | 3D positions from JSON, projected to 2D |
| **Coordinate System** | Simple 2D (0-10 range) | Pixel ↔ world conversion (meters) |
| **Environment** | `env_0.ControlEnv` | `B1KPlanningEnv` (compatible interface) |
| **Planning APIs** | 8 methods (MPC, LQR, RRT, A*, ...) | A*, RRT, straight-line (extensible) |
| **Tasks** | Tracking, path planning, STL | Path planning (extensible to multi-goal) |

---

### Extending the System

#### Add a New Planning Algorithm

1. Create file in `b1k_planning_apis/`:

```python
# b1k_planning_apis/my_planner.py

def solve_sequence(env):
    """
    My custom planning algorithm.

    Args:
        env: B1KPlanningEnv instance

    Returns:
        path: (N, 2) numpy array of waypoints
    """
    # Your algorithm here
    path = ...
    return path
```

2. Add description to `b1k_api_descriptions.py`:

```python
api_descriptions["my_planner"] = """
My custom planning algorithm.
Input: env object
Output: (N, 2) numpy array of waypoints
Best for: ...
Usage: from b1k_planning_apis.my_planner import solve_sequence as solve_sequence_my_planner
"""
```

3. Update `b1k_planning_apis/__init__.py`:

```python
from .my_planner import solve_sequence as solve_sequence_my_planner
```

#### Add Support for Multi-Goal Tasks

Modify `b1k_env.py` to support waypoint lists:

```python
class B1KMultiGoalEnv(B1KPlanningEnv):
    def __init__(self, scene_config, start_pos, goal_positions, **kwargs):
        self.goal_positions = goal_positions  # List of goals
        # Use first goal for parent class
        super().__init__(scene_config, start_pos, goal_positions[0], **kwargs)

    def evaluate(self, solution):
        # Check if path visits all goals
        # ...
```

---

### Troubleshooting

#### Issue: "Map file not found"

**Solution:** Ensure scene directory follows B1K structure:
```
scene_name/
├── layout/
│   └── floor_trav_0.png
└── json/
    └── scene_name_best.json
```

#### Issue: "Start/goal position not navigable"

**Solution:**
- Start/goal positions are sampled randomly and may land in obstacles
- Use `env.is_navigable(pos)` to validate before using
- Increase sampling attempts in `create_task_from_scene()`

#### Issue: "No path found" from A*

**Solution:**
- Check if start and goal are in the same connected component
- Traversability map may have thin walls that block paths
- Try using `floor_trav_no_obj_0.png` for cleaner maps
- Use RRT as alternative (better for complex environments)

#### Issue: RRT timeout

**Solution:**
- Increase `max_iterations` parameter
- Reduce `step_size` for finer control
- Increase `goal_bias` to guide search toward goal

#### Issue: LLM generates invalid code

**Solution:**
- Check feedback messages in output files
- Increase `max_feedback` rounds
- Verify API descriptions are clear
- Check if selected APIs are compatible with task

---

### Performance Expectations

Based on AUDR results (100% success, 1.4 avg rounds):

**Expected for B1K:**
- **Success rate:** 80-100% (depending on scene complexity)
- **Average rounds:** 1-2 rounds per task
- **Common errors:**
  - Round 0: Import issues, variable scoping
  - Round 1: Collision checking, path validation
  - Usually resolved by round 2

**Factors affecting success:**
- Scene complexity (more obstacles → harder)
- Start/goal distance
- LLM model quality (GPT-4 recommended)
- API documentation clarity

---

### Citation

If you use this integration, please cite:

**AUDR Framework:**
```
@article{audere2024,
  title={AUDR: Automatic Strategy Design and Realization for Robot Planning and Control via LLMs},
  author={...},
  year={2024}
}
```

**Behavior-1K:**
```
@article{behavior1k2024,
  title={Behavior-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation},
  author={Li, Chengshu and others},
  journal={arXiv preprint arXiv:2403.09227},
  year={2024}
}
```

---

### Contact

For questions or issues:
1. Check this README
2. Review AUDR context files in `context/`
3. Run test suite for diagnostics
4. Check B1K documentation: `/home/bchoe7/B1K/docs/NAVIGATION_GUIDE.md`

---

**Last Updated:** 2025-10-30
**Author:** Claude (Sonnet 4.5) with guidance from user
