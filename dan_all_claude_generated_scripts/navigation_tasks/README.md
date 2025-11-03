# Navigation Task Natural Language Generator

This directory contains a framework for generating detailed natural language task descriptions from BDDL specifications, with a focus on navigation-heavy tasks that require the robot to physically move between locations.

## Overview

Traditional BDDL-to-NL conversion only translates logical predicates. This framework goes further by:
- **Inferring navigation steps** (e.g., "Go to the kitchen, then to the living room")
- **Describing manipulation actions** (e.g., "Open the fridge, grasp bottles, close the fridge")
- **Generating sequential instructions** (step-by-step task execution)

### Example

**BDDL Goal**: Two bottles on top of the coffee table (bottles start in kitchen fridge)

**Generated Instructions**:
1. Go to the kitchen.
2. Approach the electric_refrigerator.
3. Open the electric_refrigerator.
4. Grasp 2 bottles from the electric_refrigerator.
5. Approach the coffee_table.
6. Place the 2 bottles on top of the coffee_table.

---

## Files

### Core Framework

1. **`navigation_task_generator_v2.py`** - Main framework (recommended)
   - Improved handling of quantified variables
   - Better object-location matching
   - Generates step-by-step navigation + manipulation instructions

2. **`navigation_task_generator.py`** - Original version
   - First implementation (kept for reference)

### Testing & Demo

3. **`demo_all_tasks.py`** - Interactive demo of all 10 tasks
   - Runs through each navigation task with pause between
   - Usage: `python demo_all_tasks.py`

4. **`test_all_navigation_tasks.py`** - Comprehensive test script
   - Tests all tasks and generates summary
   - Can export results to file
   - Usage: `python test_all_navigation_tasks.py --export results.txt`

### Documentation

5. **`curated_navigation_tasks.txt`** - List of 10 curated tasks
   - Task descriptions
   - Source and destination locations
   - Navigation patterns
   - Common manipulation actions

6. **`README.md`** - This file

---

## Usage

### Basic Usage

```bash
# Generate instructions for a specific task
python navigation_task_generator_v2.py bringing_water 0

# Run interactive demo
python demo_all_tasks.py

# Test all tasks and export results
python test_all_navigation_tasks.py --export navigation_results.txt
```

### In Python Code

```python
from navigation_task_generator_v2 import generate_task, print_task

# Generate task description
result = generate_task('bringing_water', 0)

# Access the generated content
task_name = result['task_name']
steps = result['steps']  # List of instruction strings
full_description = result['description']  # Single string with all steps

# Pretty print
print_task(result)
```

---

## The 10 Curated Tasks

| # | Task Name | Source → Destination | Objects |
|---|-----------|---------------------|---------|
| 1 | bringing_water | Kitchen (fridge) → Living room (table) | 2 bottles |
| 2 | bringing_in_mail | Garden (mailbox) → Living room (table) | Mail |
| 3 | carrying_in_groceries | Garage (car) → Kitchen (fridge) | Tomato, milk |
| 4 | bringing_laundry | Living room (hamper) → Utility room (washer) | 2 garments |
| 5 | bringing_newspaper_in | Garden (driveway) → Living room (table) | Newspaper |
| 6 | carrying_out_garden_furniture | Living room → Garden (lawn) | 2 chairs, barrow |
| 7 | bringing_in_wood | Garden → Corridor | 3 plywood pieces |
| 8 | bringing_glass_to_recycling | Kitchen → Garden (recycling bin) | Water glass |
| 9 | bringing_paper_to_recycling | Corridor → Corridor (bin) | 3 papers |
| 10 | bringing_in_kindling | Garden (driveway) → Living room (near fireplace) | 3 firewood |

---

## Framework Architecture

### Step 1: Parse BDDL
- Load activity using `Conditions` class
- Extract initial conditions (object locations, room assignments, container states)
- Extract goal conditions (target locations, container states)

### Step 2: Analyze State
```python
# Initial state
object_rooms          # object → room mapping
object_containers     # object → (container, relation) mapping
containers_open       # set of initially open containers

# Goal state
movements             # list of (objects, target, relation)
close_containers      # containers that should be closed at end
```

### Step 3: Generate Instructions
For each movement:
1. **Navigate to source room** (if different from current)
2. **Approach source container** (if object is in/on something)
3. **Open source container** (if closed)
4. **Grasp object(s)**
5. **Close source container** (if required in goal)
6. **Navigate to destination room** (if different from source)
7. **Approach destination container/surface**
8. **Open destination container** (if placing inside)
9. **Place object(s)** (with appropriate spatial relation)
10. **Close destination container** (if required in goal)

---

## Key Features

### Handling Quantified Variables

The framework properly handles BDDL quantifiers:

```lisp
(forall (?bottle.n.01 - bottle.n.01)
    (ontop ?bottle.n.01 ?coffee_table.n.01_1))
```

Correctly expands to all bottle instances: `bottle.n.01_1`, `bottle.n.01_2`

### Spatial Relationships

Generates appropriate language for different predicates:
- `ontop` → "on top of"
- `inside` → "inside"
- `nextto` → "next to"

### Container Management

Tracks and generates instructions for:
- Opening containers before accessing contents
- Closing containers when required in goal state
- Handling initially open/closed containers

### Object Grouping

Groups objects intelligently:
- Single object: "Grasp the bottle"
- Multiple objects: "Grasp 2 bottles"

---

## Limitations & Future Work

### Current Limitations

1. **Room navigation is simplified** - Doesn't generate intermediate waypoints or detailed paths
2. **No bimanual grasping** - Doesn't specify which hand or simultaneous vs. sequential grasps
3. **Assumes direct navigation** - Doesn't account for obstacles or doors between rooms
4. **Simple object grouping** - Could be smarter about batching movements
5. **No temporal constraints** - Doesn't handle explicit timing or ordering requirements

### Potential Improvements

1. **Path planning integration** - Add intermediate waypoints and door opening
2. **Bimanual manipulation** - Specify left/right hand for multi-object tasks
3. **Optimization** - Minimize redundant movements (e.g., grasp all objects at once)
4. **Context awareness** - Use scene knowledge (e.g., "the fridge is typically in the kitchen")
5. **Natural variation** - Generate multiple paraphrases of the same instruction
6. **Error handling** - Add contingencies (e.g., "if fridge is closed, open it")
7. **LLM enhancement** - Use LLMs to post-process instructions for more natural language

---

## Technical Details

### Dependencies

- Python 3.x
- BDDL library (from parent directory)
- `bddl.activity` module for parsing BDDL specifications

### Object Name Cleaning

BDDL object names like `?electric_refrigerator.n.01_1` are cleaned to `electric_refrigerator1`

Steps:
1. Remove `?` prefix (quantified variable marker)
2. Extract base name (before first `.`)
3. Extract instance number (after last `_`)
4. Combine: `base + instance`

### Goal Condition Parsing

Recursively processes nested logical operators:
- `and`, `or` - Conjunction/disjunction
- `not` - Negation (used for close container requirements)
- `forall`, `exists`, `forn` - Quantifiers
- `ontop`, `inside`, `nextto` - Spatial predicates

---

## Integration with Robot Systems

### Using with Robot Controllers

```python
from navigation_task_generator_v2 import generate_task

# Generate instructions
result = generate_task('bringing_water', 0)

# Convert to robot commands
for i, instruction in enumerate(result['steps']):
    print(f"Step {i+1}: {instruction}")

    # Parse instruction and execute
    if "Go to" in instruction:
        # Navigate to room
        room = extract_room(instruction)
        robot.navigate_to_room(room)

    elif "Grasp" in instruction:
        # Execute grasp
        obj = extract_object(instruction)
        robot.grasp(obj)

    elif "Place" in instruction:
        # Execute placement
        target = extract_target(instruction)
        robot.place(target)

    # ... etc
```

### Integration with VLMs

The generated descriptions can be used as:
1. **Prompts for VLMs** - "Here's the task: [description]. Now describe what you see."
2. **Ground truth for evaluation** - Compare VLM-generated descriptions
3. **Training data** - Fine-tune models on BDDL→NL pairs

---

## Citation

If you use this framework, please cite the BEHAVIOR benchmark and BDDL:

```
@article{li2021behavior,
  title={BEHAVIOR: Benchmark for Everyday Household Activities in Virtual, Interactive, and Ecological Environments},
  author={Li, Chengshu and others},
  journal={arXiv preprint},
  year={2021}
}
```

---

## License

Same as the parent B1K repository.

---

## Author

Created by Claude (Anthropic AI Assistant) for the B1K/BDDL repository.
