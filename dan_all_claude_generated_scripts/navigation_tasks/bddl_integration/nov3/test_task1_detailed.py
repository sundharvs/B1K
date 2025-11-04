#!/usr/bin/env python3
"""
Detailed Test for Task 1 Only

Tests Task 1 with extended feedback rounds to diagnose and fix issues.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Check API key
if not os.getenv("OPENAI_API_KEY"):
    print("❌ OPENAI_API_KEY not set")
    print("Set it with: export OPENAI_API_KEY='your-key-here'")
    sys.exit(1)

from nov3_planning_env import create_nov3_planning_env
from llm_code_synthesizer import LLMCodeSynthesizer

print("="*80)
print("TASK 1 DETAILED TEST - 10 FEEDBACK ROUNDS")
print("="*80)

# Create environment
nov3_dir = Path(__file__).parent
print(f"\n1. Creating environment from: {nov3_dir}")
env = create_nov3_planning_env(str(nov3_dir))
print("   ✓ Environment created")

# Environment diagnostics
print(f"\n2. Environment Diagnostics:")
print(f"   Map size: {env.width} x {env.height} pixels")
print(f"   World bounds: X=[{env.x_min:.1f}, {env.x_max:.1f}], Y=[{env.y_min:.1f}, {env.y_max:.1f}]")
print(f"   Resolution: {env.map_resolution} m/pixel")
print(f"   Has world_to_pixel: {hasattr(env, 'world_to_pixel')}")
print(f"   Has pixel_to_world: {hasattr(env, 'pixel_to_world')}")
print(f"   Has _binary_map: {hasattr(env, '_binary_map')}")
print(f"   Has start_pos: {hasattr(env, 'start_pos')}")
print(f"   Has goal_pos: {hasattr(env, 'goal_pos')}")

# Test waypoint resolution
print(f"\n3. Testing Waypoint Resolution:")
test_waypoints = ['refrigerator', 'kitchen', 'coffee_table', 'living_room']
waypoint_positions = env.get_waypoint_positions(test_waypoints)

for name in test_waypoints:
    if name in waypoint_positions:
        pos = waypoint_positions[name]
        navigable = env.is_navigable(pos)
        status = "✓" if navigable else "⚠"
        print(f"   {status} {name:15s} → ({pos[0]:7.2f}, {pos[1]:7.2f}) {'navigable' if navigable else 'OBSTACLE!'}")
    else:
        print(f"   ✗ {name:15s} → NOT FOUND")

# Test coordinate conversion
print(f"\n4. Testing Coordinate Conversion:")
test_pos = waypoint_positions['refrigerator']
pixel_coords = env.world_to_pixel(np.array([test_pos]))
world_coords_back = env.pixel_to_world(pixel_coords)
print(f"   World → Pixel → World:")
print(f"   Original:  ({test_pos[0]:.2f}, {test_pos[1]:.2f})")
print(f"   Pixel:     ({pixel_coords[0,0]}, {pixel_coords[0,1]})")
print(f"   Converted: ({world_coords_back[0,0]:.2f}, {world_coords_back[0,1]:.2f})")
print(f"   Round-trip error: {np.linalg.norm(np.array(test_pos) - world_coords_back[0]):.6f}m")

# Create synthesizer with 10 rounds
print(f"\n5. Creating LLM Code Synthesizer:")
output_dir = nov3_dir / "task1_debug_output"
output_dir.mkdir(exist_ok=True)
print(f"   Output directory: {output_dir}")

synthesizer = LLMCodeSynthesizer(
    env=env,
    output_dir=str(output_dir),
    max_feedback_rounds=10  # Extended rounds for debugging
)
print("   ✓ Synthesizer created (max 10 feedback rounds)")

# Task 1 details
task_id = 1
task_description = "Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room, then make sure the fridge is closed."
waypoint_names = ['refrigerator', 'kitchen', 'coffee_table', 'living_room']

print(f"\n{'='*80}")
print(f"RUNNING TASK 1 SYNTHESIS")
print(f"{'='*80}")
print(f"Description: {task_description}")
print(f"Waypoints: {waypoint_names}")
print(f"{'='*80}\n")

# Run synthesis
import numpy as np
result = synthesizer.synthesize_and_execute(
    task_id=task_id,
    task_description=task_description,
    waypoint_names=waypoint_names,
    seed=42
)

# Print detailed results
print(f"\n{'='*80}")
print(f"FINAL RESULTS")
print(f"{'='*80}")
print(f"Success: {result.success}")
print(f"Rounds attempted: {result.num_rounds}/10")
print(f"Selected APIs: {result.selected_apis}")
print(f"Execution time: {result.execution_time:.2f}s")

if result.success:
    print(f"\n✅ SUCCESS!")
    print(f"   Path length: {result.path_length:.2f}m")
    print(f"   Waypoints in path: {len(result.final_path)}")
    print(f"   Visualization: {output_dir}/task_01_SUCCESS.png")
else:
    print(f"\n❌ FAILED after {result.num_rounds} rounds")
    print(f"\nError log:")
    for i, err in enumerate(result.error_log, 1):
        print(f"\nRound {i}:")
        print(f"{err[:500]}")  # First 500 chars
        if len(err) > 500:
            print("   ...")

print(f"\n{'='*80}")
print(f"OUTPUT FILES")
print(f"{'='*80}")
print(f"Check the following files for detailed analysis:")
print(f"  Stage 1 (API Selection):")
print(f"    - {output_dir}/task_01_stage1_prompt.txt")
print(f"    - {output_dir}/task_01_stage1_response.txt")
print(f"  Stage 2 (Code Generation):")
for i in range(min(result.num_rounds, 10)):
    print(f"    Round {i}:")
    print(f"      - {output_dir}/task_01_r{i}_prompt.txt")
    print(f"      - {output_dir}/task_01_r{i}_response.txt")
    print(f"      - {output_dir}/task_01_r{i}_code.py")

if result.success:
    print(f"  Final:")
    print(f"    - {output_dir}/task_01_SUCCESS.png")
else:
    print(f"  Final:")
    print(f"    - {output_dir}/task_01_FAILED_execution.png")

print(f"\n{'='*80}")
print("ANALYSIS COMMANDS:")
print(f"{'='*80}")
print(f"# View generated code from each round:")
print(f"cat {output_dir}/task_01_r0_code.py")
print(f"cat {output_dir}/task_01_r1_code.py")
print(f"\n# View error feedback:")
print(f"cat {output_dir}/task_01_r1_prompt.txt")
print(f"\n# View visualization:")
print(f"xdg-open {output_dir}/task_01_*.png")
print(f"{'='*80}\n")
