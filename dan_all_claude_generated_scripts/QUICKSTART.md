# Quick Start Guide

## Quick Examples

### 1. Simple Converter (Easiest)
```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts
python simple_bddl_converter.py
```

Output:
```
============================================================
Example 1: Boil Water Task
============================================================
Goal Conditions:
  - cooked__water1 is real
  - kettle1 is filled cooked__water1
```

### 2. Full Converter (Most Detail)
```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl
```

### 3. Advanced Converter (Technical Details)
```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts
python advanced_bddl_converter.py ../bddl/bddl/activity_definitions/boil_water/problem0.bddl
```

## Available Activities

Here are some interesting BDDL tasks to try:

```bash
# Kitchen tasks
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/boil_water/problem0.bddl
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/chop_an_onion/problem0.bddl

# Cleaning tasks
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/clean_a_knife/problem0.bddl
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/clean_a_kitchen_table/problem0.bddl

# Organizing tasks
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/assembling_gift_baskets/problem0.bddl
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/boxing_books_up_for_storage/problem0.bddl
```

## List All Available Activities

```bash
ls ../bddl/bddl/activity_definitions/
```

## Quiet Mode (Just Goals)

```bash
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl --quiet
```

Output:
```
Task: Brewing Coffee
Goal:
  • drip_coffee1 is real
  • mug1 is contains drip_coffee1
```

## Custom Activity (Simple Converter)

```bash
python simple_bddl_converter.py assembling_gift_baskets 0
```

## Understanding the Output

### Natural Language Predicates

Common predicates and their meanings:
- `X is inside Y` - Object X is contained within object Y
- `X is on top of Y` - Object X is placed on object Y
- `X is filled Y` - Container X contains substance Y
- `X is real` - Object X exists (not future/potential)
- `X is future` - Object X will be created/generated
- `X is inroom Y` - Object X is located in room Y
- `X is contains Y` - Container X has object Y inside
- `X is insource Y` - Source X provides/contains substance Y

### Object Names

Object names are simplified:
- `kettle.n.01_1` → `kettle1`
- `cooked__water.n.01_1` → `cooked__water1`
- `table.n.01_2` → `table2` (second instance)

## Programmatic Usage

### In Your Own Python Script

```python
import sys
sys.path.insert(0, '../bddl')

from bddl.activity import Conditions, get_natural_goal_conditions

# Load a task
conds = Conditions(
    behavior_activity='boil_water',
    activity_definition=0,
    simulator_name='omnigibson'
)

# Get natural language
goals = get_natural_goal_conditions(conds)
print("Task goals:")
for goal in goals:
    print(f"  - {goal}")
```

## Troubleshooting

**Error: Module not found**
- Make sure you're in the `dan_all_claude_generated_scripts` directory
- The scripts automatically add the `bddl` module to the Python path

**Error: File not found**
- Check that the BDDL file path is correct relative to your current directory
- Use tab completion or `ls ../bddl/bddl/activity_definitions/` to see available tasks

**Error: Activity not found**
- Use the exact activity name (with underscores)
- Check available activities with: `ls ../bddl/bddl/activity_definitions/`
