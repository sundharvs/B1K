# LLM-Enhanced Constraint Analysis - Setup Guide

This guide explains how to set up and use the LLM-enhanced constraint analyzer for more robust BDDL task processing.

---

## Overview

The framework now supports two methods for constraint detection:

1. **LLM-based** (Recommended): Uses OpenAI's GPT to understand semantic meaning
2. **Keyword-based** (Fallback): Uses hardcoded keywords for pattern matching

**Benefits of LLM-based analysis:**
- ✅ Handles varied natural language expressions
- ✅ Understands semantic meaning, not just keywords
- ✅ More accurate constraint detection
- ✅ Automatically falls back to keywords if unavailable

---

## Quick Setup

### Step 1: Install OpenAI Package

```bash
pip install openai
```

### Step 2: Set API Key

Get your OpenAI API key from: https://platform.openai.com/api-keys

**Option A: Environment Variable (Recommended)**
```bash
export OPENAI_API_KEY='your-api-key-here'
```

**Option B: In Script**
```python
from llm_constraint_analyzer import LLMConstraintAnalyzer

analyzer = LLMConstraintAnalyzer(api_key='your-api-key-here')
```

### Step 3: Run Framework

```bash
# LLM will be used automatically if API key is set
python run_bddl_framework.py --all
```

---

## Installation Methods

### Method 1: Using pip

```bash
# Install OpenAI library
pip install openai

# Set API key permanently (add to ~/.bashrc or ~/.zshrc)
echo 'export OPENAI_API_KEY="your-key-here"' >> ~/.bashrc
source ~/.bashrc

# Verify installation
python -c "import openai; print('OpenAI version:', openai.__version__)"
```

### Method 2: Using conda

```bash
# Create/activate environment
conda create -n bddl_nav python=3.10
conda activate bddl_nav

# Install dependencies
pip install openai numpy matplotlib

# Set API key
export OPENAI_API_KEY='your-key-here'
```

### Method 3: Using requirements.txt

```bash
# Install all dependencies
pip install -r requirements_llm.txt

# Set API key
export OPENAI_API_KEY='your-key-here'
```

---

## Usage

### Basic Usage (Auto LLM)

```bash
# Will use LLM if API key is set, fallback to keywords otherwise
python run_bddl_framework.py --task task.json
```

### Disable LLM (Force Keyword-based)

```bash
# Use only keyword matching
python run_bddl_framework.py --task task.json --no-llm
```

### Test LLM Analyzer Directly

```bash
# Test LLM constraint analysis
cd bddl_integration
export OPENAI_API_KEY='your-key-here'

python llm_constraint_analyzer.py
```

**Output:**
```
======================================================================
LLM CONSTRAINT ANALYZER - TEST
======================================================================

TEST CASE 1
======================================================================

Description: Navigate to the kitchen, then grasp water...
Waypoints: ['kitchen', 'refrigerator', 'coffee_table']

--- ANALYSIS RESULTS ---
Temporal Constraints: YES
  → The task uses "then" which indicates a temporal ordering requirement

Spatial Constraints: YES
  → "Grasp" action requires specific positioning near the refrigerator

Ordering Constraints: YES
  → Waypoints must be visited in the specified sequence

Complexity Score: 0.75 / 1.00
Reasoning: Multiple waypoints with temporal and spatial constraints

Recommended Planner: MILP
```

---

## Configuration

### Model Selection

Default model: `gpt-4o-mini` (fast, cost-effective)

Change model:
```python
from llm_constraint_analyzer import LLMConstraintAnalyzer

analyzer = LLMConstraintAnalyzer(model='gpt-4o')  # More powerful
```

### Cost Considerations

**Approximate costs (as of 2024):**
- `gpt-4o-mini`: ~$0.0001 per task
- `gpt-4o`: ~$0.001 per task

**For 50 tasks:**
- gpt-4o-mini: ~$0.005 (half a cent)
- gpt-4o: ~$0.05 (5 cents)

**Recommendation**: Use `gpt-4o-mini` for batch processing (default)

---

## Comparison: LLM vs Keyword

### Example 1: Temporal Constraint

**Task**: "First visit the kitchen, then go to bedroom"

| Method | Detection | Reasoning |
|--------|-----------|-----------|
| **Keyword** | ✓ Detected | Matches "first", "then" |
| **LLM** | ✓ Detected | Understands temporal ordering |

### Example 2: Implicit Constraint

**Task**: "Navigate sequentially through all rooms"

| Method | Detection | Reasoning |
|--------|-----------|-----------|
| **Keyword** | ✗ Missed | "sequentially" not in keyword list |
| **LLM** | ✓ Detected | Understands semantic meaning |

### Example 3: Complex Expression

**Task**: "Make sure to reach the table before approaching the chair"

| Method | Detection | Reasoning |
|--------|-----------|-----------|
| **Keyword** | ✓ Partial | Detects "before", "approach" |
| **LLM** | ✓ Complete | Full understanding of constraint |

---

## Troubleshooting

### Issue: "OPENAI_API_KEY not set"

**Solution 1**: Set environment variable
```bash
export OPENAI_API_KEY='your-key-here'

# Verify
echo $OPENAI_API_KEY
```

**Solution 2**: Add to shell profile
```bash
# For bash
echo 'export OPENAI_API_KEY="your-key"' >> ~/.bashrc
source ~/.bashrc

# For zsh
echo 'export OPENAI_API_KEY="your-key"' >> ~/.zshrc
source ~/.zshrc
```

**Solution 3**: Use --no-llm flag
```bash
# Run without LLM
python run_bddl_framework.py --all --no-llm
```

### Issue: "openai module not found"

**Solution**:
```bash
pip install openai

# If using conda
conda install -c conda-forge openai
```

### Issue: "API rate limit exceeded"

**Solution 1**: Add delay between requests
```python
import time
# In batch processing loop
time.sleep(0.5)  # 500ms delay
```

**Solution 2**: Use smaller batches
```bash
# Process 10 tasks at a time
python run_bddl_framework.py --all --max-tasks 10
```

**Solution 3**: Upgrade API tier
- Free tier: 3 requests/minute
- Pay-as-you-go: Higher limits

### Issue: "LLM analysis failed"

Framework automatically falls back to keyword-based analysis. Check:

1. **API Key Valid**: Test at https://platform.openai.com
2. **Network Connection**: Ensure internet access
3. **Account Balance**: Check credits at OpenAI dashboard

**View detailed error**:
```bash
# Run with verbose mode
python run_bddl_framework.py --task task.json
# Will show: "Warning: LLM constraint extraction failed: <error>"
```

---

## Verification

### Test LLM is Working

```bash
# Should show "✓ LLM-enhanced constraint analysis enabled"
python run_bddl_framework.py --task ../task_dataset/01_bringing_water/nl_description.json
```

**Expected output:**
```
✓ LLM-enhanced constraint analysis enabled

======================================================================
Processing: 01_bringing_water
======================================================================

[2/4] Simplifying to navigation-only task...
  ✓ Analysis method: LLM    <-- Confirms LLM is being used
  ✓ Navigation description: ...
  ...
```

### Compare LLM vs Keyword

```bash
# Test same task with both methods
python run_bddl_framework.py --task task.json > llm_result.txt
python run_bddl_framework.py --task task.json --no-llm > keyword_result.txt

# Compare
diff llm_result.txt keyword_result.txt
```

---

## API Key Security

### Best Practices

✅ **DO:**
- Use environment variables
- Rotate keys periodically
- Use separate keys for dev/prod
- Set usage limits in OpenAI dashboard

❌ **DON'T:**
- Hardcode keys in scripts
- Commit keys to git
- Share keys publicly
- Use same key across projects

### Secure Key Storage

**Option 1: .env file** (for projects)
```bash
# Create .env file
echo "OPENAI_API_KEY=your-key" > .env

# Add to .gitignore
echo ".env" >> .gitignore

# Load in Python
from dotenv import load_dotenv
load_dotenv()
```

**Option 2: Secret manager** (for production)
```bash
# AWS Secrets Manager
aws secretsmanager get-secret-value --secret-id openai-key

# Use in script
import boto3
secret = boto3.client('secretsmanager').get_secret_value(SecretId='openai-key')
```

---

## Performance Tips

### 1. Batch Processing

```bash
# Process tasks in groups to monitor costs
for i in {1..5}; do
    python run_bddl_framework.py --all --max-tasks 10
    echo "Batch $i complete, pausing..."
    sleep 5
done
```

### 2. Cache Results

The framework automatically caches LLM analyses. Rerunning same tasks won't make additional API calls.

### 3. Use Keyword Fallback for Testing

```bash
# Quick test without API costs
python run_bddl_framework.py --all --max-tasks 5 --no-llm
```

---

## Advanced Configuration

### Custom System Prompt

Edit `llm_constraint_analyzer.py`:

```python
def _get_system_prompt(self) -> str:
    return """Your custom instructions here...

    Focus on:
    - Specific constraint types
    - Domain-specific knowledge
    - Custom complexity metrics
    """
```

### Custom Planner Selection Logic

Edit `llm_constraint_analyzer.py`, modify `recommend_planner()`:

```python
def recommend_planner(self, analysis, num_waypoints):
    # Custom logic
    if analysis.complexity_score > 0.7:
        return 'milp'

    # Your domain-specific rules
    if 'avoid' in analysis.spatial_explanation:
        return 'rrt'

    return 'astar'
```

---

## FAQ

**Q: Is the API key required?**
A: No, the framework works without it using keyword-based analysis.

**Q: What happens if LLM call fails?**
A: Automatic fallback to keyword-based analysis.

**Q: How much will 50 tasks cost?**
A: ~$0.005 with gpt-4o-mini (default), ~$0.05 with gpt-4o.

**Q: Can I use other LLM providers?**
A: Yes, modify `llm_constraint_analyzer.py` to call other APIs.

**Q: Is LLM analysis cached?**
A: Not by default, but you can add caching in the analyzer.

**Q: Can I see what the LLM returned?**
A: Yes, check `raw_response` field in `LLMConstraintAnalysis`.

---

## Support

### Get Help

1. **Check this guide first**
2. **Test LLM analyzer**: `python llm_constraint_analyzer.py`
3. **Try keyword fallback**: `--no-llm` flag
4. **Check OpenAI status**: https://status.openai.com

### Resources

- OpenAI API Docs: https://platform.openai.com/docs
- Get API Key: https://platform.openai.com/api-keys
- Pricing: https://openai.com/api/pricing/
- Rate Limits: https://platform.openai.com/docs/guides/rate-limits

---

## Quick Reference Card

```bash
# Setup (one-time)
pip install openai
export OPENAI_API_KEY='your-key-here'

# Run with LLM (automatic)
python run_bddl_framework.py --all

# Run without LLM
python run_bddl_framework.py --all --no-llm

# Test LLM directly
python llm_constraint_analyzer.py

# Check if LLM is enabled
python run_bddl_framework.py --task task.json | grep "Analysis method"
```

---

**Last Updated**: 2025-10-30
**Version**: 1.0
