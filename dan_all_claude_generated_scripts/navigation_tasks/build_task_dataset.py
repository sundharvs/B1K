#!/usr/bin/env python3
"""
Build the complete task dataset with BDDL files and NL descriptions.
"""

import sys
import os
import shutil
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))

from navigation_task_generator_v2 import generate_task


def build_dataset():
    """Build the complete dataset with BDDL files and NL descriptions."""

    # Read the 50 task names
    with open('final_50_task_names.txt', 'r') as f:
        task_names = [line.strip() for line in f if line.strip()]

    print(f"Building dataset for {len(task_names)} tasks...")

    # Base paths
    bddl_base = os.path.join('..', '..', 'bddl', 'bddl', 'activity_definitions')
    dataset_dir = 'task_dataset'

    # Create dataset directory
    os.makedirs(dataset_dir, exist_ok=True)

    # Process each task
    results = []
    failed = []

    for i, task_name in enumerate(task_names, 1):
        print(f"\n[{i}/{len(task_names)}] Processing: {task_name}")

        try:
            # Create task directory
            task_dir = os.path.join(dataset_dir, f"{i:02d}_{task_name}")
            os.makedirs(task_dir, exist_ok=True)

            # Copy BDDL file
            bddl_source = os.path.join(bddl_base, task_name, 'problem0.bddl')
            bddl_dest = os.path.join(task_dir, 'problem0.bddl')

            if os.path.exists(bddl_source):
                shutil.copy2(bddl_source, bddl_dest)
                print(f"  ✓ Copied BDDL file")
            else:
                print(f"  ✗ BDDL file not found: {bddl_source}")
                failed.append((task_name, "BDDL file not found"))
                continue

            # Generate NL description
            try:
                nl_result = generate_task(task_name, 0)

                # Save NL description (text format)
                nl_text_file = os.path.join(task_dir, 'nl_description.txt')
                with open(nl_text_file, 'w') as f:
                    f.write(f"Task: {nl_result['task_name']}\n")
                    f.write("=" * 80 + "\n\n")
                    f.write("Step-by-Step Instructions:\n")
                    f.write("-" * 80 + "\n")
                    for j, step in enumerate(nl_result['steps'], 1):
                        f.write(f"{j}. {step}\n")
                    f.write("\n" + "-" * 80 + "\n")
                    f.write("Full Description:\n")
                    f.write("-" * 80 + "\n")
                    f.write(nl_result['description'] + "\n")

                # Save NL description (JSON format)
                nl_json_file = os.path.join(task_dir, 'nl_description.json')
                with open(nl_json_file, 'w') as f:
                    json.dump(nl_result, f, indent=2)

                print(f"  ✓ Generated NL description ({len(nl_result['steps'])} steps)")

                results.append({
                    'id': i,
                    'task_name': task_name,
                    'task_dir': task_dir,
                    'step_count': len(nl_result['steps']),
                    'success': True
                })

            except Exception as e:
                print(f"  ✗ Failed to generate NL: {e}")
                failed.append((task_name, f"NL generation failed: {e}"))
                results.append({
                    'id': i,
                    'task_name': task_name,
                    'task_dir': task_dir,
                    'success': False,
                    'error': str(e)
                })

        except Exception as e:
            print(f"  ✗ Failed: {e}")
            failed.append((task_name, str(e)))

    # Generate index file
    index_file = os.path.join(dataset_dir, 'INDEX.md')
    with open(index_file, 'w') as f:
        f.write("# Navigation Task Dataset\n\n")
        f.write(f"Total tasks: {len(task_names)}\n")
        f.write(f"Successfully processed: {len([r for r in results if r.get('success', False)])}\n")
        f.write(f"Failed: {len(failed)}\n\n")

        f.write("## Task List\n\n")
        f.write("| ID | Task Name | Steps | Status |\n")
        f.write("|----|-----------|-------|--------|\n")
        for r in results:
            status = "✓" if r.get('success', False) else "✗"
            steps = r.get('step_count', '-')
            f.write(f"| {r['id']:02d} | {r['task_name']} | {steps} | {status} |\n")

        if failed:
            f.write("\n## Failed Tasks\n\n")
            for task_name, error in failed:
                f.write(f"- **{task_name}**: {error}\n")

        f.write("\n## Directory Structure\n\n")
        f.write("```\n")
        f.write("task_dataset/\n")
        f.write("├── INDEX.md (this file)\n")
        f.write("├── 01_bringing_water/\n")
        f.write("│   ├── problem0.bddl\n")
        f.write("│   ├── nl_description.txt\n")
        f.write("│   └── nl_description.json\n")
        f.write("├── 02_bringing_in_mail/\n")
        f.write("│   ├── problem0.bddl\n")
        f.write("│   ├── nl_description.txt\n")
        f.write("│   └── nl_description.json\n")
        f.write("...\n")
        f.write("```\n")

    print(f"\n\n{'=' * 80}")
    print("DATASET BUILD COMPLETE")
    print("=" * 80)
    print(f"Total tasks: {len(task_names)}")
    print(f"Successfully processed: {len([r for r in results if r.get('success', False)])}")
    print(f"Failed: {len(failed)}")
    print(f"\nDataset location: {dataset_dir}/")
    print(f"Index file: {index_file}")

    if failed:
        print(f"\nFailed tasks:")
        for task_name, error in failed:
            print(f"  - {task_name}: {error}")

    return results, failed


if __name__ == '__main__':
    results, failed = build_dataset()
