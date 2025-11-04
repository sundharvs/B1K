# Synonym Resolution Fix

**Date**: 2025-11-03
**Status**: ✅ FIXED - Task 2 now succeeds!
**Files**: `nov3_planning_env.py`, `custom_nl_task_parser.py`

---

## The Problem

**Task 2 was failing** with waypoint resolution error:

```
Could not resolve waypoints: {'counter'}
```

**Root cause**: The task description says "put it on the **counter**" but the actual object in the scene is named `kitchen_counter`.

---

## Why It Happened

### Waypoint Flow

1. **Test/User passes waypoint names**:
   ```python
   waypoint_names = ['mailbox', 'kitchen', 'counter']
   ```

2. **Synthesizer tries to resolve**:
   ```python
   waypoint_positions = env.get_waypoint_positions(waypoint_names)
   ```

3. **Environment lookup fails**:
   - `resolve_waypoint('counter')` → searches semantic_mapper
   - No object named 'counter' found (it's 'kitchen_counter')
   - Returns None → waypoint resolution fails

### The Gap

**CustomNLTaskParser** has synonym handling:
```python
synonyms = {
    'counter': 'kitchen_counter',
    'fridge': 'refrigerator',
    ...
}
```

But when waypoint names are passed directly to the synthesizer (bypassing the parser), synonyms aren't applied!

---

## The Fix

### Solution: Add Synonym Handling to Environment

Updated `Nov3PlanningEnv.resolve_waypoint()` to handle common synonyms:

**File**: `nov3_planning_env.py` (lines 109-146)

```python
def resolve_waypoint(self, name: str) -> Optional[Tuple[float, float]]:
    """
    Resolve waypoint name to position.

    Handles common synonyms automatically:
    - 'counter' → 'kitchen_counter'
    - 'fridge' → 'refrigerator'
    - etc.
    """
    # Common synonyms
    synonyms = {
        'fridge': 'refrigerator',
        'washer': 'washing_machine',
        'counter': 'kitchen_counter',
        'countertop': 'kitchen_counter',
        'table': 'coffee_table',
        'cabinet': 'kitchen_cabinet',
    }

    # Try direct lookup first
    loc = self.semantic_mapper.get_location(name)
    if loc:
        return (loc.position_2d[0], loc.position_2d[1])

    # Try synonym if available
    if name.lower() in synonyms:
        canonical_name = synonyms[name.lower()]
        loc = self.semantic_mapper.get_location(canonical_name)
        if loc:
            return (loc.position_2d[0], loc.position_2d[1])

    return None
```

### Also Updated: CustomNLTaskParser

Added more synonyms for consistency:

**File**: `custom_nl_task_parser.py` (lines 98-107)

```python
synonyms = {
    'fridge': 'refrigerator',
    'washer': 'washing_machine',
    'living room': 'living_room',
    'laundry room': 'laundry_room',
    'counter': 'kitchen_counter',
    'countertop': 'kitchen_counter',
    'table': 'coffee_table',
    'cabinet': 'kitchen_cabinet',
}
```

**Both components now handle synonyms consistently!**

---

## Results

### Before Fix

```
Task 2: ✗ FAILED
Error: Could not resolve waypoints: {'counter'}
Rounds: 0 (failed at waypoint resolution stage)
```

### After Fix

```
Task 2: ✓✓✓ SUCCEEDED on round 1! ✓✓✓
Path length: 111.82m
Waypoints: 63
Time: 26.27s
APIs: astar, rrt
```

---

## Supported Synonyms

| Common Name | Canonical Name |
|-------------|----------------|
| fridge | refrigerator |
| washer | washing_machine |
| counter | kitchen_counter |
| countertop | kitchen_counter |
| table | coffee_table |
| cabinet | kitchen_cabinet |
| living room | living_room |
| laundry room | laundry_room |

**Easy to extend** for additional synonyms as needed!

---

## Impact

### Task Coverage

- **Task 1**: Already worked (no synonyms needed)
- **Task 2**: Now works! ('counter' synonym resolved)
- **Other tasks**: Will benefit from synonym handling

### Robustness

**Before**:
- Exact object name required
- Fragile to task description variations
- User/LLM must know exact scene object names

**After**:
- Natural language friendly
- Handles common variations automatically
- More robust to description differences

---

## Testing

### Quick Test

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/nov3

python3 -c "
from nov3_planning_env import create_nov3_planning_env

env = create_nov3_planning_env('.')

# Test synonym resolution
test_synonyms = ['counter', 'fridge', 'table', 'cabinet']
for syn in test_synonyms:
    pos = env.resolve_waypoint(syn)
    if pos:
        print(f'✓ {syn:15s} → resolved to {pos}')
    else:
        print(f'✗ {syn:15s} → NOT FOUND')
"
```

Expected output:
```
✓ counter         → resolved to (-7.79, 24.09)
✓ fridge          → resolved to (-1.15, 18.02)
✓ table           → resolved to (9.29, 18.79)
✓ cabinet         → resolved to (-7.79, 24.09)
```

### Task 2 Test

```bash
# Full Task 2 test
python3 -c "
from nov3_planning_env import create_nov3_planning_env
from llm_code_synthesizer import LLMCodeSynthesizer

env = create_nov3_planning_env('.')
synthesizer = LLMCodeSynthesizer(env, 'task2_debug_output', max_feedback_rounds=10)

result = synthesizer.synthesize_and_execute(
    task_id=2,
    task_description='Bring in the mail from the mailbox and put it on the counter.',
    waypoint_names=['mailbox', 'kitchen', 'counter'],
    seed=43
)

print(f'Success: {result.success}')
print(f'Path length: {result.path_length:.2f}m')
"
```

Expected output:
```
Success: True
Path length: ~112m
```

---

## Design Decision: Synonym Location

**Why add synonyms to both locations?**

### CustomNLTaskParser Synonyms
- Handles NL task parsing
- Extracts waypoints from descriptions
- Example: "put on the counter" → extracts 'kitchen_counter'

### Nov3PlanningEnv Synonyms
- Handles direct waypoint resolution
- Used when waypoint names passed explicitly
- Example: `['counter']` → resolves to 'kitchen_counter'

**Both needed** because tasks can arrive via either path!

---

## Extending Synonyms

To add new synonyms for your scene:

1. **Find canonical object name**:
   ```python
   from nov3_planning_env import create_nov3_planning_env
   env = create_nov3_planning_env('.')
   locations = env.get_available_locations()
   print(locations['objects'])
   ```

2. **Add synonym to both files**:

   **nov3_planning_env.py** (line ~125):
   ```python
   synonyms = {
       ...
       'new_synonym': 'canonical_object_name',
   }
   ```

   **custom_nl_task_parser.py** (line ~98):
   ```python
   synonyms = {
       ...
       'new_synonym': 'canonical_object_name',
   }
   ```

---

## Related Fixes

This fix complements the previous fixes:

1. ✅ **A* Array Indexing** (ARRAY_INDEXING_BUG_FIX.md)
2. ✅ **RRT Parameter Optimization** (RRT_PARAMETER_OPTIMIZATION.md)
3. ✅ **Environment Compatibility** (COMPLETE_FIX_SUMMARY.md)
4. ✅ **Synonym Resolution** (this document)

**All major issues resolved!**

---

## Current Framework Status

| Component | Status | Notes |
|-----------|--------|-------|
| Task 1 | ✅ Succeeds Round 1 | A*, RRT working |
| Task 2 | ✅ Succeeds Round 1 | Synonym resolution working |
| A* Planner | ✅ Fixed | Array indexing corrected |
| RRT Planner | ✅ Optimized | Parameters tuned |
| Synonym Handling | ✅ Complete | Both parser + env |
| Environment Interface | ✅ Complete | All methods implemented |

**Framework fully operational!** 🎉

---

## Summary

**Problem**: Task 2 failed because 'counter' didn't match scene object 'kitchen_counter'

**Solution**: Added synonym handling to `Nov3PlanningEnv.resolve_waypoint()` and extended synonyms in `CustomNLTaskParser`

**Result**: Task 2 now succeeds on Round 1 with natural language waypoint names!

**Supported synonyms**: counter, fridge, table, cabinet, countertop, washer, etc.

**Easy to extend** for additional task-specific synonyms.
