# Quick Start Guide - Navigation Task Generator

## Quick Test

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks

# Test a single task
python navigation_task_generator_v2.py bringing_water 0
```

## Expected Output

```
================================================================================
TASK: Bringing Water
================================================================================

STEP-BY-STEP INSTRUCTIONS:
--------------------------------------------------------------------------------
1. Go to the kitchen.
2. Approach the electric_refrigerator1.
3. Open the electric_refrigerator1.
4. Grasp 2 bottles from the electric_refrigerator1.
5. Approach the coffee_table1.
6. Place the 2 bottles on top of the coffee_table1.

--------------------------------------------------------------------------------
FULL DESCRIPTION:
--------------------------------------------------------------------------------
Go to the kitchen. Approach the electric_refrigerator1. Open the electric_refrigerator1.
Grasp 2 bottles from the electric_refrigerator1. Approach the coffee_table1.
Place the 2 bottles on top of the coffee_table1.
================================================================================
```

## Try All 10 Tasks

```bash
# Interactive demo (press Enter between tasks)
python demo_all_tasks.py

# Or test them individually:
python navigation_task_generator_v2.py bringing_water 0
python navigation_task_generator_v2.py bringing_in_mail 0
python navigation_task_generator_v2.py carrying_in_groceries 0
python navigation_task_generator_v2.py bringing_laundry 0
python navigation_task_generator_v2.py bringing_newspaper_in 0
python navigation_task_generator_v2.py carrying_out_garden_furniture 0
python navigation_task_generator_v2.py bringing_in_wood 0
python navigation_task_generator_v2.py bringing_glass_to_recycling 0
python navigation_task_generator_v2.py bringing_paper_to_recycling 0
python navigation_task_generator_v2.py bringing_in_kindling 0
```

## Using in Your Code

```python
from navigation_task_generator_v2 import generate_task

# Generate instructions
result = generate_task('bringing_water', 0)

# Access the results
print(f"Task: {result['task_name']}")
print(f"\nInstructions:")
for i, step in enumerate(result['steps'], 1):
    print(f"{i}. {step}")

print(f"\nFull: {result['description']}")
```

## Key Features

### What It Does
✅ Identifies source and destination rooms
✅ Generates navigation steps ("Go to the kitchen")
✅ Includes manipulation actions ("Open the fridge", "Grasp bottles")
✅ Handles container operations
✅ Groups multiple objects intelligently
✅ Sequences steps in logical order

### Example: Bringing Water

**BDDL Input:**
- Initial: 2 bottles inside refrigerator (in kitchen)
- Goal: All bottles on top of coffee table (in living room)

**Generated Output:**
1. Go to the kitchen
2. Approach the refrigerator
3. Open the refrigerator
4. Grasp 2 bottles from the refrigerator
5. Approach the coffee table
6. Place the 2 bottles on top of the coffee table

## Customization

### Modify for Different Output Format

```python
from navigation_task_generator_v2 import NavigationTaskGenerator

gen = NavigationTaskGenerator('bringing_water', 0)
result = gen.generate()

# Custom formatting
for step in result['steps']:
    # Your custom processing
    modified_step = step.replace('Approach', 'Move to')
    print(modified_step)
```

### Export to JSON

```python
import json
from navigation_task_generator_v2 import generate_task

result = generate_task('bringing_water', 0)

# Save as JSON
with open('task_instructions.json', 'w') as f:
    json.dump(result, f, indent=2)
```

## Common Tasks

### Kitchen Tasks
- `bringing_water` - Bring bottles from fridge to living room
- `carrying_in_groceries` - Bring groceries from garage to kitchen

### Cleaning/Organization
- `bringing_glass_to_recycling` - Take glass from kitchen to recycling
- `bringing_paper_to_recycling` - Collect papers and put in recycling

### Outdoor
- `bringing_in_mail` - Get mail from mailbox to house
- `bringing_newspaper_in` - Get newspaper from driveway
- `bringing_in_kindling` - Bring firewood from outside to fireplace

### Household Chores
- `bringing_laundry` - Take clothes from hamper to washer
- `carrying_out_garden_furniture` - Move furniture to garden

## Troubleshooting

**Error: Module not found**
- Make sure you're in the `navigation_tasks` directory
- The script adds the bddl module to the path automatically

**Strange output (e.g., "Open the driveway")**
- Some BDDL predicates are interpreted as containers even when they're surfaces
- This is a known limitation - the framework assumes objects "ontop" of something might need to open it

**Missing navigation steps**
- The framework infers navigation from room changes
- If objects stay in the same room, no "Go to" step is generated

## Next Steps

1. Read the full `README.md` for architecture details
2. Check `curated_navigation_tasks.txt` for task descriptions
3. Explore the code in `navigation_task_generator_v2.py`
4. Integrate with your robot/VLM system
