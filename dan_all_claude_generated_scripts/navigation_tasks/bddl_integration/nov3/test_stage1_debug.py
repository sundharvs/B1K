"""
Debug Stage 1 API Selection

Tests Stage 1 in isolation to diagnose failures.
"""

import os
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nov3_planning_env import create_nov3_planning_env
from planning_api_descriptions import create_stage1_prompt, format_api_list_for_prompt

# Test environment creation
print("="*70)
print("STAGE 1 DEBUG TEST")
print("="*70)

# Check API key
if not os.getenv("OPENAI_API_KEY"):
    print("\n✗ OPENAI_API_KEY not set")
    sys.exit(1)
print("✓ API key found")

# Create environment
print("\nCreating environment...")
try:
    nov3_dir = Path(__file__).parent
    env = create_nov3_planning_env(str(nov3_dir))
    print("✓ Environment created")
except Exception as e:
    print(f"✗ Environment creation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Get locations
print("\nGetting available locations...")
try:
    locations = env.get_available_locations()
    print(f"✓ Rooms: {len(locations.get('rooms', []))} rooms")
    print(f"✓ Objects: {len(locations.get('objects', []))} objects")
    print(f"  Sample rooms: {locations['rooms'][:5]}")
    print(f"  Sample objects: {locations['objects'][:5]}")
except Exception as e:
    print(f"✗ Failed to get locations: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test prompt creation
print("\nCreating Stage 1 prompt...")
try:
    task = "Take both bottles out of the fridge and put them on the coffee table"
    prompt = create_stage1_prompt(task, locations)
    print(f"✓ Prompt created ({len(prompt)} chars)")
    print(f"\nFirst 500 chars of prompt:")
    print(prompt[:500])
    print("...")
    print(f"\nLast 300 chars of prompt:")
    print("...")
    print(prompt[-300:])
except Exception as e:
    print(f"✗ Prompt creation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test LLM call
print("\n" + "="*70)
print("Testing LLM API call...")
print("="*70)
try:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    print("Calling GPT-4o...")
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert in robotics path planning."},
            {"role": "user", "content": prompt}
        ],
        seed=42,
        temperature=0.1,
        max_tokens=2048
    )

    response_text = response.choices[0].message.content
    print(f"✓ LLM response received ({len(response_text)} chars)")
    print(f"\nResponse:\n{response_text}")

    # Try parsing
    import re
    import ast

    print("\n" + "="*70)
    print("Parsing API list...")
    print("="*70)

    match = re.search(r"ANSWER\s*=\s*(\[[^\]]*\])", response_text, re.IGNORECASE)
    if match:
        api_list_str = match.group(1)
        print(f"✓ Found ANSWER: {api_list_str}")

        api_list = ast.literal_eval(api_list_str)
        print(f"✓ Parsed as: {api_list}")

        api_list_lower = [api.lower() for api in api_list]
        print(f"✓ Normalized: {api_list_lower}")
    else:
        print("✗ Could not find ANSWER pattern in response")

        # Try looking in code blocks
        if "```" in response_text:
            print("\nLooking in code blocks...")
            code_blocks = re.findall(r'```(?:.*?)\n(.*?)\n```', response_text, re.DOTALL)
            print(f"Found {len(code_blocks)} code blocks")
            for i, block in enumerate(code_blocks):
                print(f"\nBlock {i+1}:")
                print(block[:200])

                match = re.search(r"ANSWER\s*=\s*(\[[^\]]*\])", block)
                if match:
                    print(f"  ✓ Found ANSWER in block: {match.group(1)}")

except Exception as e:
    print(f"✗ LLM call failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("✓ All tests passed!")
print("="*70)
