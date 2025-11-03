"""
B1K LLM-based Path Planner

Orchestrates LLM-based path planning for B1K scenes.
Adapted from AUDR's run_llm_test.py with B1K-specific modifications.
"""

import os
import sys
import argparse
import json
import re
import ast
import traceback
import importlib.util
import numpy as np
from pathlib import Path
from openai import OpenAI

# Add b1k_adapters to path
sys.path.insert(0, str(Path(__file__).parent))

from b1k_env import B1KPlanningEnv, create_b1k_planning_env
from b1k_scene_config import load_b1k_scene
from b1k_api_descriptions import api_descriptions, format_api_list_for_prompt, get_api_code_snippet


def parse_to_code(response: str, filepath: str) -> bool:
    """
    Extract Python code from LLM response and save to file.

    Args:
        response: LLM response containing code blocks
        filepath: Where to save extracted code

    Returns:
        True if code was successfully extracted, False otherwise
    """
    try:
        code_block_pattern = re.compile(r'```python\n(.*?)\n```', re.DOTALL)
        code_blocks = code_block_pattern.findall(response)

        if code_blocks:
            with open(filepath, "w") as f:
                for item in code_blocks:
                    if "import numpy as np" not in item:
                        f.write("import numpy as np\n")
                    f.write(item)
                    break  # Only use first code block
            return True
        else:
            return False
    except Exception as e:
        print(f"Error parsing code: {e}")
        return False


def load_function_from_file(filepath: str, func_name: str):
    """
    Dynamically load a function from a Python file.

    Args:
        filepath: Path to Python file
        func_name: Name of function to load

    Returns:
        (function, error_info) tuple
    """
    try:
        error_info = None
        module_name = os.path.splitext(os.path.basename(filepath))[0]
        spec = importlib.util.spec_from_file_location(module_name, filepath)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        llm_function = getattr(module, func_name)
        return llm_function, error_info
    except (ImportError, AttributeError, FileNotFoundError, SyntaxError) as e:
        error_info = f"Failed to load '{func_name}' from '{filepath}': {e}\n"
        error_info += traceback.format_exc()
        return None, error_info
    except Exception as e:
        error_info = f"Unexpected error loading module: {e}\n"
        error_info += traceback.format_exc()
        return None, error_info


def call_llm_api(client, prompt: str, seed: int, temperature: float = 0.1, messages=None):
    """
    Call OpenAI API.

    Args:
        client: OpenAI client
        prompt: User prompt
        seed: Random seed
        temperature: Sampling temperature
        messages: Optional conversation history

    Returns:
        (response_text, updated_messages) tuple
    """
    if messages is None:
        messages = [{"role": "system", "content": "You are a helpful assistant expert in robotics path planning."}]

    messages.append({"role": "user", "content": prompt})

    completion = client.chat.completions.create(
        model="gpt-4o",
        seed=seed,
        temperature=temperature,
        max_tokens=4096,
        messages=messages
    )

    response = completion.choices[0].message.content
    messages.append({"role": "assistant", "content": response})

    return response, messages


def parse_api_list(response: str):
    """
    Parse API list from LLM response.

    Expected format: ANSWER=['api1', 'api2', ...]

    Args:
        response: LLM response

    Returns:
        List of API names, or None if parsing failed
    """
    try:
        match = re.search(r"ANSWER\s*=\s*(\[[^\]]*\])", response)
        if match:
            result = ast.literal_eval(match.group(1))
            return [api.lower() for api in result]
        else:
            return None
    except Exception as e:
        print(f"Error parsing API list: {e}")
        return None


def run_llm_planning(
    env: B1KPlanningEnv,
    output_dir: str,
    trial_idx: int,
    client: OpenAI,
    seed: int = 42,
    max_feedback_rounds: int = 3,
    two_stage: bool = True
):
    """
    Run LLM-based planning for a single trial.

    Args:
        env: B1K planning environment
        output_dir: Directory to save outputs
        trial_idx: Trial index
        client: OpenAI client
        seed: Random seed
        max_feedback_rounds: Maximum feedback iterations
        two_stage: If True, use two-stage prompting (API selection → code generation)

    Returns:
        Dictionary with results
    """
    os.makedirs(output_dir, exist_ok=True)

    results = {
        'trial_idx': trial_idx,
        'success': False,
        'num_rounds': 0,
        'selected_apis': [],
        'final_path': None,
        'path_length': None,
        'error_log': []
    }

    messages = None

    # ===== Stage 1: API Selection (if two_stage) =====
    if two_stage:
        prompt_stage1 = "Imagine you are an expert in planning and control for robotics. "
        prompt_stage1 += env.description + "\n\n"
        prompt_stage1 += "We provide you some planning APIs you can call. "
        prompt_stage1 += format_api_list_for_prompt() + "\n"
        prompt_stage1 += "Please list the tool API name(s) you need to use (1~2 APIs recommended), "
        prompt_stage1 += "in the format of `ANSWER=['api_name']` in a ```plaintxt block```"

        # Save prompt
        with open(f"{output_dir}/trial_{trial_idx:04d}_stage1_prompt.txt", "w") as f:
            f.write(prompt_stage1)

        print(f"\n{'='*60}\nStage 1: API Selection\n{'='*60}")
        print(prompt_stage1)

        # Call LLM
        response_stage1, messages = call_llm_api(client, prompt_stage1, seed=seed)

        # Save response
        with open(f"{output_dir}/trial_{trial_idx:04d}_stage1_response.txt", "w") as f:
            f.write(response_stage1)

        print(f"\n{'='*60}\nLLM Response:\n{'='*60}")
        print(response_stage1)

        # Parse API selection
        selected_apis = parse_api_list(response_stage1)
        if selected_apis is None:
            selected_apis = ['astar']  # Default fallback
            print(f"Warning: Could not parse API selection, using default: {selected_apis}")

        results['selected_apis'] = selected_apis
        print(f"\nSelected APIs: {selected_apis}")

        # ===== Stage 2: Code Generation =====
        prompt_stage2 = "Here are the code implementations of the selected APIs:\n\n"

        for api_name in selected_apis:
            if api_name in api_descriptions:
                prompt_stage2 += f"### {api_name.upper()} API:\n"
                prompt_stage2 += f"Description: {api_descriptions[api_name]}\n\n"
                prompt_stage2 += f"Code snippet:\n```python\n"
                prompt_stage2 += get_api_code_snippet(api_name)
                prompt_stage2 += "\n```\n\n"

        prompt_stage2 += "Now, please implement a Python function `find_path(env)` that uses these APIs "
        prompt_stage2 += "to generate a path from start to goal.\n\n"
        prompt_stage2 += "The env object has the following attributes:\n"
        prompt_stage2 += f"- {env.get_env_api_description()}\n\n"
        prompt_stage2 += "The function should return a (N, 2) numpy array of waypoints.\n"
        prompt_stage2 += "Import the selected APIs using: `from b1k_planning_apis.{api_name} import solve_sequence as solve_sequence_{api_name}`\n\n"
        prompt_stage2 += "Keep the code simple and focused on calling the appropriate API(s)."

        prompt = prompt_stage2
    else:
        # Single-stage prompting
        prompt = "Imagine you are an expert in planning and control for robotics. "
        prompt += env.description + "\n\n"
        prompt += "Please implement a Python function `find_path(env)` to solve this planning problem.\n"
        prompt += f"The env object has: {env.get_env_api_description()}\n\n"
        prompt += "You can use planning algorithms like A*, RRT, etc.\n"
        prompt += "The function should return a (N, 2) numpy array of waypoints from start to goal."

    # Save main prompt
    with open(f"{output_dir}/trial_{trial_idx:04d}_r0_prompt.txt", "w") as f:
        f.write(prompt)

    print(f"\n{'='*60}\nMain Prompt:\n{'='*60}")
    print(prompt)

    # Call LLM
    response, messages = call_llm_api(client, prompt, seed=seed, messages=messages)

    # Save response
    with open(f"{output_dir}/trial_{trial_idx:04d}_r0_response.txt", "w") as f:
        f.write(response)

    print(f"\n{'='*60}\nLLM Response:\n{'='*60}")
    print(response)

    # ===== Execute and Evaluate =====
    for round_idx in range(max_feedback_rounds + 1):
        results['num_rounds'] = round_idx + 1

        # Parse code
        code_filepath = f"{output_dir}/trial_{trial_idx:04d}_r{round_idx}_code.py"
        parse_success = parse_to_code(response, code_filepath)

        if not parse_success:
            error_msg = "Failed to parse code from LLM response."
            results['error_log'].append({'round': round_idx, 'error': error_msg})
            print(f"\nError: {error_msg}")

            if round_idx < max_feedback_rounds:
                # Give feedback
                feedback = f"Round {round_idx + 1}: The code could not be parsed. "
                feedback += "Please ensure your code is in a ```python code block."
                response, messages = call_llm_api(client, feedback, seed=seed + round_idx + 1, messages=messages)
                continue
            else:
                break

        # Load function
        find_path_func, load_error = load_function_from_file(code_filepath, "find_path")

        if find_path_func is None:
            error_msg = f"Syntax/Import Error:\n{load_error}"
            results['error_log'].append({'round': round_idx, 'error': error_msg})
            print(f"\nError: {error_msg}")

            if round_idx < max_feedback_rounds:
                feedback = f"Round {round_idx + 1}: {error_msg}\n"
                feedback += "Please fix the errors and provide corrected code."
                response, messages = call_llm_api(client, feedback, seed=seed + round_idx + 1, messages=messages)
                continue
            else:
                break

        # Execute function
        try:
            path = find_path_func(env)
        except Exception as e:
            error_msg = f"Runtime Error:\n{traceback.format_exc()}"
            results['error_log'].append({'round': round_idx, 'error': error_msg})
            print(f"\nError: {error_msg}")

            if round_idx < max_feedback_rounds:
                feedback = f"Round {round_idx + 1}: Runtime error occurred:\n{error_msg}\n"
                feedback += "Please fix the error and provide corrected code."
                response, messages = call_llm_api(client, feedback, seed=seed + round_idx + 1, messages=messages)
                continue
            else:
                break

        # Evaluate solution
        eval_result = env.evaluate(path)

        if eval_result['success']:
            print(f"\n{'='*60}\nSUCCESS!\n{'='*60}")
            print(eval_result['diagnose'])

            results['success'] = True
            results['final_path'] = path.tolist() if path is not None else None
            results['path_length'] = eval_result.get('path_length')

            # Save visualization
            import matplotlib.pyplot as plt
            env.visualization(path)
            plt.savefig(f"{output_dir}/trial_{trial_idx:04d}_path.png", dpi=100, bbox_inches='tight')
            plt.close()

            break
        else:
            error_msg = f"Planning failed: {eval_result['diagnose']}"
            results['error_log'].append({'round': round_idx, 'error': error_msg})
            print(f"\nError: {error_msg}")

            if round_idx < max_feedback_rounds:
                feedback = f"Round {round_idx + 1}: {error_msg}\n"
                feedback += "Please revise your solution."
                response, messages = call_llm_api(client, feedback, seed=seed + round_idx + 1, messages=messages)

                # Save feedback round
                with open(f"{output_dir}/trial_{trial_idx:04d}_r{round_idx+1}_prompt.txt", "w") as f:
                    f.write(feedback)
                with open(f"{output_dir}/trial_{trial_idx:04d}_r{round_idx+1}_response.txt", "w") as f:
                    f.write(response)
            else:
                break

    # Save results
    with open(f"{output_dir}/trial_{trial_idx:04d}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser("B1K LLM-based Path Planner")
    parser.add_argument("--scene_dir", type=str, required=True, help="Path to B1K scene directory")
    parser.add_argument("--output_dir", type=str, default="./b1k_llm_planning_outputs", help="Output directory")
    parser.add_argument("--num_trials", type=int, default=5, help="Number of trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max_feedback", type=int, default=3, help="Max feedback rounds")
    parser.add_argument("--two_stage", action='store_true', default=True, help="Use two-stage prompting")
    parser.add_argument("--floor", type=int, default=0, help="Floor number")

    args = parser.parse_args()

    # Initialize OpenAI client
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Run trials
    all_results = []

    for trial_idx in range(args.num_trials):
        print(f"\n{'#'*60}\nTrial {trial_idx + 1}/{args.num_trials}\n{'#'*60}")

        # Create environment with random start/goal
        env = create_b1k_planning_env(
            args.scene_dir,
            random_start_goal=True,
            seed=args.seed + trial_idx,
            floor=args.floor,
            include_object_obstacles=True,
            furniture_only=True
        )

        # Run planning
        results = run_llm_planning(
            env=env,
            output_dir=args.output_dir,
            trial_idx=trial_idx,
            client=client,
            seed=args.seed + trial_idx * 100,
            max_feedback_rounds=args.max_feedback,
            two_stage=args.two_stage
        )

        all_results.append(results)

        # Print summary
        print(f"\nTrial {trial_idx}: {'SUCCESS' if results['success'] else 'FAILED'} "
              f"(rounds: {results['num_rounds']})")

    # Save summary
    summary = {
        'total_trials': args.num_trials,
        'successes': sum(1 for r in all_results if r['success']),
        'avg_rounds': np.mean([r['num_rounds'] for r in all_results]),
        'results': all_results
    }

    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}\nFinal Summary\n{'='*60}")
    print(f"Total trials: {summary['total_trials']}")
    print(f"Successes: {summary['successes']} ({summary['successes']/summary['total_trials']*100:.1f}%)")
    print(f"Average rounds: {summary['avg_rounds']:.2f}")
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
