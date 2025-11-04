# Navigation Task Dataset

This directory contains 50 navigation-heavy BDDL tasks with their corresponding natural language descriptions.

## Overview

Each task includes:
- **BDDL file** (`problem0.bddl`) - Original task specification in BDDL format
- **NL description (text)** (`nl_description.txt`) - Human-readable step-by-step instructions
- **NL description (JSON)** (`nl_description.json`) - Machine-readable format with task name, steps array, and full description

## Statistics

- **Total tasks**: 50
- **Successfully processed**: 49
- **Failed**: 1 (cleaning_sneakers)
- **Average steps per task**: ~7 steps
- **Step range**: 1-35 steps

## Dataset Structure

```
task_dataset/
├── INDEX.md                                  # Complete task list with statistics
├── README.md                                 # This file
├── 01_bringing_water/
│   ├── problem0.bddl                        # Original BDDL specification
│   ├── nl_description.txt                   # Human-readable instructions
│   └── nl_description.json                  # Machine-readable format
├── 02_bringing_in_mail/
│   ├── problem0.bddl
│   ├── nl_description.txt
│   └── nl_description.json
...
├── 50_putting_away_toys/
│   ├── problem0.bddl
│   ├── nl_description.txt
│   └── nl_description.json
```

## Task Categories

### Bringing/Carrying Tasks (10 tasks)
Tasks involving transporting objects between locations:
- bringing_water, bringing_in_mail, carrying_in_groceries, bringing_laundry
- bringing_newspaper_in, carrying_out_garden_furniture, bringing_in_wood
- bringing_glass_to_recycling, bringing_paper_to_recycling, bringing_in_kindling

### Cleaning Tasks (30 tasks)
Tasks involving cleaning items and navigating to get supplies or dispose of waste:
- clean_your_house_after_a_wild_party, cleaning_barbecue_grill, cleaning_the_pool
- clean_a_kitchen_table, clean_a_mattress, cleaning_shoes, cleaning_windows
- clean_up_after_a_dinner_party (most complex: 35 steps!)
- And many more...

### Changing/Maintaining Tasks (6 tasks)
Tasks involving replacing or maintaining items:
- changing_dogs_water, changing_light_bulbs, chlorinating_the_pool
- turning_out_all_lights_before_sleep

### Collecting/Organization Tasks (4 tasks)
Tasks involving gathering and organizing items:
- collecting_dishes_from_around_house, unpacking_moving_van
- boxing_food_after_dinner, putting_away_toys

## Example Task

**Task ID**: 01 (bringing_water)

**BDDL Goal**: Two bottles should be on top of the coffee table (bottles start in kitchen fridge)

**Generated NL Instructions**:
1. Go to the kitchen.
2. Approach the electric_refrigerator1.
3. Open the electric_refrigerator1.
4. Grasp 2 bottles from the electric_refrigerator1.
5. Approach the coffee_table1.
6. Place the 2 bottles on top of the coffee_table1.

## File Formats

### nl_description.txt
Plain text format with:
- Task name
- Step-by-step instructions (numbered list)
- Full description (single paragraph)

### nl_description.json
JSON format with fields:
```json
{
  "task_name": "Bringing Water",
  "steps": [
    "Go to the kitchen.",
    "Approach the electric_refrigerator1.",
    ...
  ],
  "description": "Go to the kitchen. Approach the electric_refrigerator1. ..."
}
```

### problem0.bddl
Standard BDDL format with:
- Objects declaration
- Initial conditions (`:init`)
- Goal conditions (`:goal`)

## Usage

### Python

```python
import json
import os

# Load task
task_dir = 'task_dataset/01_bringing_water'

# Read BDDL
with open(f'{task_dir}/problem0.bddl', 'r') as f:
    bddl_content = f.read()

# Read NL description (JSON)
with open(f'{task_dir}/nl_description.json', 'r') as f:
    nl_data = json.load(f)

print(f"Task: {nl_data['task_name']}")
print(f"Steps: {len(nl_data['steps'])}")
for i, step in enumerate(nl_data['steps'], 1):
    print(f"{i}. {step}")
```

### Command Line

```bash
# View all tasks
cat task_dataset/INDEX.md

# View specific task description
cat task_dataset/01_bringing_water/nl_description.txt

# View BDDL file
cat task_dataset/01_bringing_water/problem0.bddl

# Count total files
find task_dataset -name "*.bddl" | wc -l

# List tasks by step count
grep "| ✓ |" task_dataset/INDEX.md | sort -t'|' -k3 -n
```

## Room Transitions

Tasks involve navigation between these rooms:
- **Kitchen** ↔ Living room, Dining room, Bathroom, Garden
- **Bedroom** ↔ Bathroom, Closet
- **Garden** ↔ Living room, Kitchen, Bathroom, Garage
- **Garage** ↔ Garden, Kitchen, Storage room
- **Utility room** ↔ Living room, Corridor

Most common transitions:
1. Kitchen ↔ Dining room (8 tasks)
2. Bedroom ↔ Bathroom (7 tasks)
3. Garden ↔ Living room (6 tasks)
4. Kitchen ↔ Bathroom (5 tasks)

## Notable Tasks

### Most Complex
**clean_up_after_a_dinner_party** - 35 steps
- Involves collecting dishes from dining room and cleaning them in kitchen
- Multiple objects and locations

### Highest Room Count
**turning_out_all_lights_before_sleep** - 7 rooms
- Navigates through: child's room, dining room, bathroom, kitchen, living room, garage, garden

### Most Efficient
**unpacking_moving_van** - 22 steps, 4 rooms
- Systematically moves items from garage/garden to bedroom and kitchen

## Known Issues

1. **cleaning_sneakers** - Failed to generate NL description
   - Error: slice indices issue in generator
   - BDDL file is present, but NL generation needs fixing

2. **Some tasks have only 1 step**
   - These tasks may have complex BDDL goals that our framework doesn't fully parse
   - The BDDL files are still valid and complete

## Applications

This dataset can be used for:
1. **Robot task planning** - Train robots to follow navigation + manipulation instructions
2. **VLM evaluation** - Test vision-language models on task understanding
3. **BDDL-to-NL translation** - Benchmark for formal language → natural language
4. **Embodied AI research** - Train agents in simulated environments
5. **Task decomposition** - Study how complex tasks break into navigation + manipulation primitives

## Generation Details

- **Framework**: navigation_task_generator_v2.py
- **Source**: BDDL library (BEHAVIOR benchmark)
- **Generated**: October 30, 2024
- **Selection criteria**: Tasks with 2+ rooms (navigation-heavy)
- **Diversity**: Selected from 139 candidates to maximize variety

## Citation

If you use this dataset, please cite:

```
@article{li2021behavior,
  title={BEHAVIOR: Benchmark for Everyday Household Activities in Virtual,
         Interactive, and Ecological Environments},
  author={Li, Chengshu and others},
  journal={arXiv preprint},
  year={2021}
}
```

## License

Same as the parent B1K/BDDL repository.

## Contact

For questions or issues with this dataset:
- Check `INDEX.md` for task status
- Review parent directory README for framework documentation
- Original BDDL files are in `bddl/bddl/activity_definitions/`
