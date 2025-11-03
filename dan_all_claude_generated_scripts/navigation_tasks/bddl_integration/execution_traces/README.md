# Execution Traces - 5 BDDL Tasks

This directory contains detailed execution traces for 5 diverse BDDL navigation tasks run through the complete framework pipeline.

## Quick Navigation

- **[MASTER_SUMMARY.md](MASTER_SUMMARY.md)** - Start here! Executive summary of all 5 tasks
- Individual task traces below ↓

---

## Task Summaries

### ✅ [Task 1: Bringing Water](task_01_bringing_water/EXECUTION_TRACE.md)
- **Status**: ❌ Failed (RRT timeout)
- **Time**: 20.65s
- **Highlights**: Complete LLM interaction, MILP success, approach position calculation
- **Lesson**: Scene disconnection is real

### [Task 2: Bringing In Mail](task_02_bringing_in_mail/EXECUTION_TRACE.md)
- **Status**: ❌ Failed (missing object)
- **Time**: 0.02s
- **Highlights**: Fast fail, scene-task mismatch
- **Lesson**: Pre-validate object existence

### ✅ [Task 3: Carrying In Groceries](task_03_carrying_in_groceries/EXECUTION_TRACE.md)
- **Status**: ✅ Success (degenerate)
- **Time**: 0.28s
- **Highlights**: Start==goal, trivial MILP, quick RRT
- **Lesson**: Success doesn't mean semantically correct

### [Task 4: Bringing Laundry](task_04_bringing_laundry/EXECUTION_TRACE.md)
- **Status**: ❌ Failed (missing objects)
- **Time**: 0.01s
- **Highlights**: Scene lacks laundry facilities
- **Lesson**: Scene type matters

### [Task 5: Bringing Newspaper In](task_05_bringing_newspaper_in/EXECUTION_TRACE.md)
- **Status**: ❌ Failed (indoor/outdoor mismatch)
- **Time**: 0.01s
- **Highlights**: Indoor scene can't handle outdoor task
- **Lesson**: Need scene classification

---

## What's Documented

Each trace includes:

✅ **Input Task** (BDDL JSON)
✅ **LLM Interactions** (prompts + responses)
✅ **Waypoint Resolution** (step-by-step)
✅ **Planning Execution** (MILP + RRT)
✅ **Feedback Loops** (triggered or not)
✅ **Failure Analysis** (root cause)
✅ **Code Flow** (call stack)
✅ **Performance Metrics** (timing breakdown)
✅ **Lessons Learned** (improvements)

---

## Key Findings

**Success Rate**: 20% (1/5 tasks)

**Failure Breakdown**:
- 60% Scene-task mismatch (missing objects)
- 20% Scene type mismatch (indoor/outdoor)
- 20% Scene disconnection (non-connected regions)

**Critical Insight**: 80% of failures are preventable with scene compatibility pre-checks!

---

## Files in Each Task Directory

```
task_XX_name/
├── execution_log.txt      # Full console output
└── EXECUTION_TRACE.md     # Detailed analysis
```

---

## How to Use These Traces

**For Debugging**:
1. Check MASTER_SUMMARY.md for overview
2. Dive into specific task trace for details
3. Look at execution_log.txt for raw output

**For Learning**:
- See how LLM constraints guide planning
- Understand feedback loop triggering
- Learn failure modes and mitigations

**For Improvement**:
- Identify common failure patterns
- Extract recommendations
- Prioritize fixes

---

## Reproduction

To reproduce these runs:

```bash
# Single task
python run_bddl_framework.py \
  --task ../task_dataset/01_bringing_water/nl_description.json \
  --force-planner hybrid

# Batch (all 5 tasks)
python batch_test_framework.py \
  --task-list 1,2,3,4,5 \
  --planner hybrid
```

---

*Execution traces generated: October 31, 2025*
*Framework version: 1.0*
