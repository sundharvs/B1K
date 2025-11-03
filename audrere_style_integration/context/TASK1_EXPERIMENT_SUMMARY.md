# Task 1 (Path Planning) Experiment - Runtime Log Summary

**Experiment**: Path planning with obstacle avoidance using RRT
**Log File**: `experiment_task1_runtime.log`
**Command**: `python run_llm_test.py -e task1_api_fresh --task_type 1 --llm_mode API 2>&1 | tee experiment_task1_runtime.log`
**Date**: 2025-10-30
**Duration**: 6 minutes 30 seconds

---

## Experiment Configuration

- **Task Type**: 1 (Path Planning - reach goal while avoiding obstacles)
- **LLM Mode**: API (two-stage: select tools → implement glue code)
- **Number of Trials**: 10
- **Timeout**: 10 seconds per execution
- **Max Feedback Rounds**: 5

---

## Results Summary

| Metric | Value |
|--------|-------|
| **Total Trials** | 10 |
| **Success Rate** | 100% (10/10) |
| **Average Rounds** | 1.40 |
| **First-Try Success** | 60% (6 trials) |
| **Needed Feedback** | 40% (4 trials) |
| **API Selected** | RRT (100% of trials) |
| **Total Runtime** | 390.82 seconds |
| **Avg Time/Trial** | 37.86 seconds |

### Round Distribution
- **1 round** (immediate success): 6 trials (60%)
- **2 rounds** (1 feedback iteration): 4 trials (40%)

---

## What the Log Captures

### 1. Initial Prompts
Each trial starts with a detailed task description:
```
Imagine you are an expert in planning and control for robotics. 
Try to solve the following path planning problem. 
You are at point (8.805, 9.736). 
The goal is to reach the point (0.459, 2.313) while avoiding obstacles...
```

### 2. API Selection (Round 0)
LLM chooses which tools to use:
```plaintext
ANSWER=['rrt']
```
100% consistency - RRT chosen for all path planning tasks.

### 3. Code Generation
After receiving RRT API code, LLM generates implementation:
```python
def find_path(env):
    def config_collision_fn(point):
        for obs in env.obstacles:
            # Collision detection logic
```

### 4. Error Detection and Feedback
When errors occur (4 out of 10 trials):
```
RUNTIME ERROR: Traceback (most recent call last):
  File "trial_0001_r0_llm_code.py", line 40, in find_path
    path, _, _ = solve_sequence_rrt(
  ...
NameError: name 'env' is not defined
```

### 5. LLM Corrections
After feedback, LLM fixes the error:
```python
# Fixed: Define collision functions INSIDE find_path()
def find_path(env):
    def config_collision_fn(point):  # Now env is in scope
        for obs in env.obstacles:
            ...
```

### 6. Success Confirmation
```
FEEDBACK 1 $$$$$$$$$$$$$$$$$$$$$$$$$
#TRIAL[0001/0010] success:1.00  rounds:1.50 | time/trial:11.82s
```

---

## Common Error Pattern

**Issue**: Variable Scoping (40% of trials)
- **Problem**: Collision check functions defined outside `find_path()` scope
- **Error**: `NameError: name 'env' is not defined`
- **Fix**: Move function definitions inside `find_path()` to capture `env` in closure
- **Fix Rate**: 100% (all 4 errors fixed on first feedback)

---

## Sample Logged Content

### Trial 1 - Full Feedback Loop

**Round 0**: Initial attempt
- Selects: `['rrt']`
- Generates code with scoping error
- Error: `NameError` in `config_collision_fn`

**Round 1**: After feedback
- Receives full traceback
- Moves functions inside `find_path()`
- Success! RRT finds collision-free path

**Metrics**:
- Status: success
- Rounds: 1.5 (0.5 for selection, 1 for fix)
- Time: 11.82s

---

## Log File Statistics

- **Size**: 53 KB
- **Lines**: 677
- **Format**: Human-readable text with clear section markers
- **Contents**:
  - Prompts (task descriptions)
  - LLM responses (API selections, code)
  - Error tracebacks
  - Feedback messages
  - Success/failure status
  - Timing information

---

## Key Observations

1. **Consistent Tool Selection**: LLM never chose wrong API for path planning
2. **Effective Feedback**: 100% of errors corrected in 1 round
3. **Predictable Errors**: Same scoping issue across multiple trials
4. **No Cross-Trial Learning**: Each trial starts fresh, same error can repeat
5. **High Success Rate**: Despite errors, 100% eventual success

---

## Comparison: Task 0 vs Task 1

| Aspect | Task 0 (Tracking) | Task 1 (Planning) |
|--------|-------------------|-------------------|
| **Problem Type** | Follow trajectory | Reach goal + avoid obstacles |
| **API Choice** | MPC/LQR | RRT |
| **Common Error** | Import naming | Variable scoping |
| **First-Try Success** | 77% | 60% |
| **Avg Rounds** | 1.3 | 1.4 |
| **Success Rate** | 100% | 100% |

---

## Files Generated

From this experiment:
```
exps/task1_api_fresh/
├── trial_0000_r0_prompt.txt          # Initial prompts
├── trial_0000_r0_response.txt        # LLM responses
├── trial_0000_r0_llm_code.py         # Generated code
├── trial_0000_metrics.json           # Quantitative metrics
├── trial_0000_viz.png                # Path visualization
├── trial_0000_r_conversation.txt     # Full conversation log
└── ... (repeated for trials 1-9)
```

Plus:
- `experiment_task1_runtime.log` - Complete console output
- `all_metrics.json` - Aggregated statistics

---

## Usage for Future Reference

This log demonstrates:
1. ✅ Two-stage prompting strategy (select → implement)
2. ✅ Effective feedback mechanism with tracebacks
3. ✅ LLM's ability to compose algorithmic tools
4. ✅ Common failure modes for callback-heavy APIs
5. ✅ Importance of clear error messages

**For your new implementation**: This log shows exactly what information to provide in prompts and feedback to achieve high success rates.

---

**Generated**: 2025-10-30
**Experiment**: task1_api_fresh
**Framework**: LLM Planning & Control (API Mode)
