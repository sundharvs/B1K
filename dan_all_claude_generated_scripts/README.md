# BDDL to Natural Language Conversion Scripts

This folder contains example scripts demonstrating how to convert BDDL (Behavior Domain Definition Language) task specifications into natural language descriptions.

## Overview

The B1K repository uses BDDL to formally specify robotic tasks. These scripts leverage the existing BDDL parsing framework to convert formal specifications into human-readable natural language.

## Scripts

### 1. `bddl_to_natural_language.py`

**Full-featured converter** that takes a BDDL file path and outputs comprehensive natural language descriptions.

#### Usage:

```bash
# Full output with all details
python bddl_to_natural_language.py <path_to_bddl_file>

# Minimal output (just task goals)
python bddl_to_natural_language.py <path_to_bddl_file> --quiet
```

#### Examples:

```bash
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/boil_water/problem0.bddl
python bddl_to_natural_language.py ../bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl --quiet
```

#### Features:
- Parses BDDL files from the filesystem
- Displays objects in the scene
- Shows initial conditions in natural language
- Shows goal conditions in natural language
- Provides a task summary
- Supports `--quiet` mode for minimal output

---

### 2. `simple_bddl_converter.py`

**Minimal example** showing the core conversion functionality with hardcoded examples.

#### Usage:

```bash
# Run with built-in examples (boil_water and brewing_coffee)
python simple_bddl_converter.py

# Convert a specific activity
python simple_bddl_converter.py <activity_name> [problem_number]
```

#### Examples:

```bash
# Built-in examples
python simple_bddl_converter.py

# Custom activity
python simple_bddl_converter.py cleaning_shoes 0
python simple_bddl_converter.py assembling_gift_baskets
```

#### Features:
- Simple, easy-to-understand code
- Built-in examples for reference
- Command-line support for custom activities
- Minimal dependencies

---

## How It Works

### Core Framework

The conversion uses the BDDL parsing framework located in `bddl/bddl/`:

1. **`Conditions` class** (`bddl/bddl/activity.py`):
   - Parses BDDL problem files
   - Stores parsed objects, initial conditions, and goal conditions

2. **Natural Language Generation** (`bddl/bddl/parsing.py`):
   - `gen_natural_language_condition()` - Core recursive converter
   - `gen_natural_language_conditions()` - Batch converter
   - Handles logical operators: `and`, `or`, `not`, `imply`
   - Handles quantifiers: `forall`, `exists`, `forn`, `forpairs`
   - Converts predicates to readable phrases

3. **API Functions** (`bddl/bddl/activity.py`):
   - `get_natural_initial_conditions()` - Convert initial conditions
   - `get_natural_goal_conditions()` - Convert goal conditions

### Conversion Process

```
BDDL File → Parse Problem → Extract Conditions → Generate Natural Language
```

Example BDDL:
```lisp
(:goal
    (and
        (real ?cooked__water.n.01_1)
        (filled ?kettle.n.01_1 ?cooked__water.n.01_1)
    )
)
```

Natural Language Output:
- `cooked__water1 is real`
- `kettle1 is filled cooked__water1`

---

## Sample Output

### Boil Water Task

```
============================================================
Example 1: Boil Water Task
============================================================

Initial Conditions:
  - kettle1 is inside cabinet1
  - kettle1 is filled water1
  - sink1 is insource water1
  - agent1 is on top of floor1

Goal Conditions:
  - cooked__water1 is real
  - kettle1 is filled cooked__water1
```

### Brewing Coffee Task

```
============================================================
Example 2: Brewing Coffee Task
============================================================

Initial Conditions:
  - coffee_bean__jar1 is filled coffee_bean1
  - coffee_bean__jar1 is on top of countertop1
  - coffee_maker1 is on top of countertop1
  - mug1 is on top of countertop1

Goal Conditions:
  - drip_coffee1 is real
  - mug1 is contains drip_coffee1
```

---

## File Locations

### Main BDDL Framework Files

| Component | File Path | Key Functions |
|-----------|-----------|---------------|
| Natural Language Generator | `bddl/bddl/parsing.py` | `gen_natural_language_condition()` (lines 291-338) |
| Activity API | `bddl/bddl/activity.py` | `get_natural_initial_conditions()`, `get_natural_goal_conditions()` |
| Predicate Mapping | `bddl/bddl/config.py` | `READABLE_PREDICATE_NAMES` dict |
| Task Integration | `omnigibson/tasks/behavior_task.py` | `show_instruction()` method |

### BDDL Task Definitions

All BDDL task definitions are located in:
```
bddl/bddl/activity_definitions/<activity_name>/problem0.bddl
```

Examples:
- `bddl/bddl/activity_definitions/boil_water/problem0.bddl`
- `bddl/bddl/activity_definitions/brewing_coffee/problem0.bddl`
- `bddl/bddl/activity_definitions/cleaning_shoes/problem0.bddl`

---

## Requirements

- Python 3.x
- BDDL module (included in the parent directory)
- Access to the `bddl/` directory in the repository

---

## Notes

### Predicate Translation

The framework includes mappings for common predicates:
- `ontop` → "on top of"
- `nextto` → "next to"
- `inside` → "inside"
- `filled` → "filled"
- etc.

### Object Name Formatting

Object names are automatically cleaned:
- `table.n.01_1` → `table1`
- `?kettle.n.01_1` → `kettle1`

### Quantifiers and Operators

Natural language patterns:
- `(and ...)` → comma-separated with "and"
- `(or ...)` → "any combination of these"
- `(not ...)` → "the following is NOT true: ..."
- `(forall ?x ...)` → "for every x, ..."
- `(exists ?x ...)` → "for at least one x, ..."

---

## Integration with OmniGibson

These conversion functions are used in the OmniGibson simulator to:
1. Display task instructions to users
2. Provide human-readable goal descriptions
3. Show current task state in natural language

See `omnigibson/tasks/behavior_task.py` for integration details.

---

## Future Enhancements

Potential improvements:
- Support for custom predicate name mappings
- More sophisticated natural language generation
- Support for complex nested quantifiers
- Export to different formats (JSON, XML, etc.)
- Batch conversion of multiple BDDL files

---

## Author

Created by Claude (Anthropic AI Assistant) for the B1K repository.

## License

Same as the parent B1K repository.
