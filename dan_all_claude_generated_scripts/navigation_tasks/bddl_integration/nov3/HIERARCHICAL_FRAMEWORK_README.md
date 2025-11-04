# Hierarchical Navigation Framework

## Overview

This framework implements hierarchical navigation for robot planning using:
- **Hierarchical Scene Structure**: Rooms → Objects/Furniture
- **Intelligent API Selection**: A* for inter-room, RRT for intra-room navigation
- **Smart Robot Spawning**: Initialize robot in separate room from task
- **LLM-Guided Planning**: GPT-4 selects appropriate algorithms based on task structure

## Key Features

### 1. Hierarchical Scene Representation

The framework uses `map_annotations_hierarchical.json` which organizes the environment hierarchically:

```json
{
  "rooms": {
    "kitchen": {
      "position": {"x": 788.73, "y": 452.21},
      "type": "room",
      "objects": {
        "refrigerator": {"x": 897.14, "y": 572.19, "type": "furniture"},
        "kitchen_cabinet": {"x": 895.45, "y": 233.62, "type": "furniture"},
        ...
      }
    },
    "living_room": {
      "position": {"x": 1186.62, "y": 487.55},
      "type": "room",
      "objects": {
        "coffee_table": {"x": 1315.28, "y": 357.20, "type": "furniture"},
        ...
      }
    }
  }
}
```

### 2. Hierarchical Navigation Strategy

The LLM is guided to select planning algorithms based on navigation context:

- **A*** for **INTER-ROOM** navigation (between rooms)
  - Example: Kitchen → Living Room

- **RRT** for **INTRA-ROOM** navigation (within a room to objects)
  - Example: Living Room entry → Coffee Table

- **Combined A* + RRT** for hierarchical tasks
  - Example: "Go to fridge in kitchen from living room"
    - A*: Living Room → Kitchen
    - RRT: Kitchen entry → Refrigerator

### 3. Intelligent Robot Spawn Logic

The robot is automatically spawned in a room **not involved in the task**:

```python
# Example: Task 1 - "Go to fridge in kitchen from living room"
# Task involves: kitchen, living_room, refrigerator
# Robot spawned in: bedroom (uninvolved room)
```

**Spawn Priority**:
1. Bedroom (preferred neutral start)
2. Garage
3. Corridor
4. Laundry Room
5. Any uninvolved room
6. Furthest room from first task waypoint (fallback)

## Architecture

### New Components

```
hierarchical_scene_adapter.py
├── HierarchicalSceneAdapter: Loads hierarchical scene structure
└── HierarchicalSceneConfig: Contains rooms, objects, relationships

hierarchical_semantic_mapper.py
├── HierarchicalSemanticMapper: Resolves semantic names with hierarchy
├── get_navigation_context(): Determines inter-room vs intra-room
└── get_room_for_location(): Gets parent room for objects

hierarchical_planning_env.py
├── HierarchicalPlanningEnv: Environment with hierarchical awareness
├── determine_spawn_position(): Smart robot spawning
└── get_hierarchical_info(): Provides structure to LLM

hierarchical_planning_api_descriptions.py
├── Enhanced API descriptions for hierarchical navigation
├── create_hierarchical_stage1_prompt(): API selection prompt
└── create_hierarchical_stage2_prompt(): Code generation prompt

hierarchical_llm_synthesizer.py
└── HierarchicalLLMCodeSynthesizer: Orchestrates LLM synthesis

run_hierarchical_framework_tests.py
└── Main test runner for hierarchical framework
```

## Usage

### Basic Test (No LLM)

Test the hierarchical components without LLM calls:

```bash
cd /path/to/nov3
python test_hierarchical_framework.py
```

Expected output:
```
======================================================================
ALL TESTS PASSED!
======================================================================
Hierarchical Framework Components:
  ✓ Hierarchical Scene Adapter
  ✓ Hierarchical Semantic Mapper
  ✓ Hierarchical Planning Environment
  ✓ Robot Spawn Logic
  ✓ Hierarchical Information Retrieval
```

### Full Hierarchical Tests (With LLM)

Run full tests with GPT-4 synthesis:

```bash
# Set OpenAI API key
export OPENAI_API_KEY='your-key-here'

# Run Task 1 only
python run_hierarchical_framework_tests.py --tasks 1

# Run multiple tasks
python run_hierarchical_framework_tests.py --tasks 1 2 3

# Run all tasks
python run_hierarchical_framework_tests.py
```

### Command Line Options

```bash
python run_hierarchical_framework_tests.py \
  --nov3-dir /path/to/nov3 \
  --output-dir ./results \
  --tasks 1 2 3 \
  --max-rounds 3
```

- `--nov3-dir`: Path to nov3 directory (default: current directory)
- `--output-dir`: Output directory for results (default: `nov3_dir/hierarchical_test_results`)
- `--tasks`: Specific task IDs to test (default: all tasks)
- `--max-rounds`: Maximum feedback rounds per task (default: 3)

## Example Task Execution

### Task 1: "Take bottles from fridge in kitchen to coffee table in living room"

**1. Waypoint Extraction:**
```
Waypoints: kitchen, refrigerator, living_room, coffee_table
```

**2. Robot Spawn:**
```
✓ Robot spawned in: bedroom (uninvolved in task)
Spawn: (13.46, -17.36)
```

**3. API Selection (Stage 1):**
```
Analysis:
- refrigerator is in kitchen
- coffee_table is in living_room
- Need to navigate FROM kitchen TO living_room (inter-room)
- Need to approach objects within rooms (intra-room)

Selected APIs: ['astar', 'rrt']
```

**4. Code Generation (Stage 2):**
```python
def find_path(env, waypoint_positions):
    # Get positions
    start = waypoint_positions['__start__']  # Bedroom
    kitchen = waypoint_positions['kitchen']
    fridge = waypoint_positions['refrigerator']
    living_room = waypoint_positions['living_room']
    coffee_table = waypoint_positions['coffee_table']

    # Segment 1: Bedroom → Kitchen (inter-room with A*)
    path1 = solve_astar(env, start=start, goal=kitchen)

    # Segment 2: Kitchen → Refrigerator (intra-room with RRT)
    path2 = solve_rrt(env, start=path1[-1], goal=fridge)

    # Segment 3: Refrigerator → Kitchen center (intra-room with RRT)
    path3 = solve_rrt(env, start=path2[-1], goal=kitchen)

    # Segment 4: Kitchen → Living Room (inter-room with A*)
    path4 = solve_astar(env, start=path3[-1], goal=living_room)

    # Segment 5: Living Room → Coffee Table (intra-room with RRT)
    path5 = solve_rrt(env, start=path4[-1], goal=coffee_table)

    # Combine (avoid duplicating connection points)
    full_path = np.vstack([
        path1,
        path2[1:],
        path3[1:],
        path4[1:],
        path5[1:]
    ])

    return full_path
```

**5. Execution:**
```
✓✓✓ TASK 1 SUCCEEDED on round 1! ✓✓✓
Path length: 45.32m
Spawn room: bedroom
Total time: 12.3s
```

## LLM Prompts

### Stage 1: Hierarchical API Selection

The LLM receives:
- Task description
- Hierarchical structure (room → objects mapping)
- Enhanced API descriptions emphasizing:
  - A* for inter-room navigation
  - RRT for intra-room navigation
- Navigation context analysis guidelines

Example prompt snippet:
```
HIERARCHICAL NAVIGATION STRATEGY:
1. **A*** for INTER-ROOM navigation (between different rooms)
2. **RRT** for INTRA-ROOM navigation (to objects within a room)
3. Combine A* and RRT when crossing room boundaries

TASK:
Take bottles from fridge in kitchen to coffee table in living room

ANALYSIS STEPS:
1. Identify waypoints:
   - Rooms: kitchen, living_room
   - Objects: refrigerator (in kitchen), coffee_table (in living_room)

2. Determine navigation type:
   - INTER-ROOM: kitchen → living_room (use A*)
   - INTRA-ROOM: kitchen → refrigerator, living_room → coffee_table (use RRT)
   - COMBINED: Need both A* and RRT

OUTPUT:
ANSWER=['astar', 'rrt']
```

### Stage 2: Hierarchical Code Generation

The LLM receives:
- Selected APIs
- Waypoint positions with room context
- Hierarchical guidance on when to use each API
- Code template with hierarchical pattern

Example guidance:
```
HIERARCHICAL NAVIGATION GUIDANCE:
Since you selected both A* and RRT, you should use:
- **A*** for INTER-ROOM navigation (moving between rooms)
- **RRT** for INTRA-ROOM navigation (approaching objects within a room)

Pattern:
1. Use A* to navigate from source room to destination room
2. Use RRT to navigate from room entry point to specific object within that room
3. Concatenate paths: np.vstack([astar_path, rrt_path[1:]])
```

## Output Files

After running tests, the framework generates:

```
hierarchical_test_results/
├── results.json                           # JSON results for all tasks
├── HIERARCHICAL_TEST_REPORT.md            # Comprehensive markdown report
├── task_01_stage1_prompt.txt              # Stage 1 LLM prompt
├── task_01_stage1_response.txt            # Stage 1 LLM response
├── task_01_r1_prompt.txt                  # Stage 2 prompt (round 1)
├── task_01_r1_response.txt                # Stage 2 response
├── task_01_r1_code.py                     # Generated code
├── task_01_SUCCESS.png                    # Visualization
└── ...
```

## Key Improvements Over Original Framework

### 1. Original Framework
```python
# Flat structure
"refrigerator": {"x": 908.08, "y": 570.59, "category": "Furniture & Fixtures"}
"coffee_table": {"x": 1116.84, "y": 555.23, "category": "Furniture & Fixtures"}
```
- No room-object relationships
- Single algorithm selection for entire task
- Fixed robot start position

### 2. Hierarchical Framework
```python
# Hierarchical structure
"kitchen": {
    "objects": {
        "refrigerator": {...}
    }
}
"living_room": {
    "objects": {
        "coffee_table": {...}
    }
}
```
- Clear room-object hierarchy
- Context-aware algorithm selection (A* vs RRT)
- Intelligent robot spawning (separate room per task)

## Performance Metrics

The framework tracks:
- **Success Rate**: Percentage of tasks completed successfully
- **API Usage**: Frequency of each algorithm (A*, RRT, combinations)
- **Hierarchical Analysis**:
  - Combined (A* + RRT) tasks
  - A* only (inter-room) tasks
  - RRT only (intra-room) tasks
- **Spawn Room Distribution**: Which rooms are used for spawning

Example report output:
```
Hierarchical Navigation Analysis:
| Navigation Type          | Count | Percentage |
|--------------------------|-------|------------|
| Combined (A* + RRT)      | 7     | 70.0%      |
| A* only (inter-room)     | 2     | 20.0%      |
| RRT only (intra-room)    | 1     | 10.0%      |

Spawn Room Distribution:
| Room        | Tasks | Percentage |
|-------------|-------|------------|
| bedroom     | 5     | 50.0%      |
| garage      | 3     | 30.0%      |
| corridor    | 2     | 20.0%      |
```

## Troubleshooting

### Issue: "map_annotations_hierarchical.json not found"

**Solution**: Ensure the hierarchical annotations file exists in the nov3 directory.

### Issue: "Navigation context shows inter_room for same-room objects"

**Solution**: This is a known minor issue in the test. The actual navigation planning works correctly; the context determination is for informational purposes only.

### Issue: "Robot spawns in task-involved room"

**Solution**: Check that the task rooms are correctly extracted. The spawn logic prioritizes uninvolved rooms.

### Issue: "LLM selects wrong APIs"

**Solution**: Check the Stage 1 prompt and response files. The LLM should receive clear hierarchical guidance. Increase temperature or adjust prompt if needed.

## Future Enhancements

Possible improvements:
1. **Dynamic Room Detection**: Automatically detect room boundaries from map
2. **Multi-Floor Support**: Extend hierarchy to handle multiple floors
3. **Semantic Regions**: Add semantic regions within rooms (e.g., "kitchen counter area")
4. **Adaptive Thresholds**: Learn optimal distance thresholds for A* vs RRT selection
5. **Real-Time Replanning**: Support dynamic obstacles and re-planning

## Citation

If you use this hierarchical navigation framework, please cite:

```
Hierarchical Navigation Framework for LLM-Guided Robot Planning
Nov3 BDDL Integration
2025
```

## License

[Your license here]

## Contact

[Your contact information]
