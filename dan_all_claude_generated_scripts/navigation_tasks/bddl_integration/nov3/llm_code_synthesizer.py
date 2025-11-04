"""
LLM Code Synthesizer for Navigation Planning

Orchestrates 2-stage LLM-based code synthesis:
1. Stage 1: Choose planning APIs based on task
2. Stage 2: Generate Python code using chosen APIs
3. Execute and validate with feedback loop
"""

import os
import sys
import re
import ast
import json
import time
import traceback
import importlib.util
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from openai import OpenAI

from nov3_planning_env import Nov3PlanningEnv, create_nov3_planning_env
from planning_api_descriptions import (
    format_api_list_for_prompt,
    create_stage1_prompt,
    create_stage2_prompt,
    get_all_api_names
)


@dataclass
class SynthesisResult:
    """Results from code synthesis and execution."""
    task_id: int
    task_description: str
    waypoint_names: List[str]
    success: bool
    num_rounds: int
    selected_apis: List[str]
    final_path: Optional[np.ndarray]
    path_length: Optional[float]
    execution_time: float
    error_log: List[str]
    generated_code: Optional[str]


class LLMCodeSynthesizer:
    """
    Synthesizes navigation code using GPT-4.

    Workflow:
    1. Stage 1: Analyze task → Select APIs (MILP TSP, A*, RRT, etc.)
    2. Stage 2: Generate Python code using selected APIs
    3. Execute code with feedback loop (max 3-5 rounds)
    """

    def __init__(
        self,
        env: Nov3PlanningEnv,
        output_dir: str,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        max_feedback_rounds: int = 3
    ):
        """
        Initialize synthesizer.

        Args:
            env: Nov3 planning environment
            output_dir: Directory to save generated code and results
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: OpenAI model to use
            max_feedback_rounds: Maximum retry rounds with feedback
        """
        self.env = env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required (OPENAI_API_KEY env var or api_key parameter)")

        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.max_feedback_rounds = max_feedback_rounds

    def synthesize_and_execute(
        self,
        task_id: int,
        task_description: str,
        waypoint_names: List[str],
        seed: int = 42
    ) -> SynthesisResult:
        """
        Synthesize code for task and execute with feedback loop.

        Args:
            task_id: Task identifier
            task_description: Natural language task description
            waypoint_names: List of waypoint names to visit
            seed: Random seed for reproducibility

        Returns:
            SynthesisResult with execution details
        """
        print(f"\n{'='*70}")
        print(f"TASK {task_id}: LLM CODE SYNTHESIS")
        print(f"{'='*70}")
        print(f"Description: {task_description[:100]}...")
        print(f"Waypoints: {waypoint_names}")

        start_time = time.time()

        result = SynthesisResult(
            task_id=task_id,
            task_description=task_description,
            waypoint_names=waypoint_names,
            success=False,
            num_rounds=0,
            selected_apis=[],
            final_path=None,
            path_length=None,
            execution_time=0.0,
            error_log=[],
            generated_code=None
        )

        # Resolve waypoints (handle duplicates in waypoint_names)
        waypoint_positions = self.env.get_waypoint_positions(waypoint_names)
        unique_waypoint_names = set(waypoint_names)
        if len(waypoint_positions) != len(unique_waypoint_names):
            missing = unique_waypoint_names - set(waypoint_positions.keys())
            error_msg = f"Could not resolve waypoints: {missing}"
            result.error_log.append(error_msg)
            result.execution_time = time.time() - start_time
            print(f"\n✗ {error_msg}")

            # Create failure visualization
            failure_path = self.output_dir / f"task_{task_id:02d}_FAILED_waypoint_resolution.png"
            self.env.visualize_failure(
                save_path=str(failure_path),
                waypoint_positions=waypoint_positions,
                failed_waypoints=list(missing),
                error_stage="Waypoint Resolution",
                error_message=error_msg
            )

            return result

        print(f"✓ Resolved {len(waypoint_positions)}/{len(unique_waypoint_names)} waypoints")

        # Stage 1: API Selection
        print(f"\n{'─'*70}")
        print("STAGE 1: API SELECTION")
        print(f"{'─'*70}")

        selected_apis = self._stage1_select_apis(
            task_description,
            waypoint_positions,
            task_id,
            seed
        )

        if not selected_apis:
            error_msg = "Failed to select APIs"
            result.error_log.append(error_msg)
            result.execution_time = time.time() - start_time
            print(f"\n✗ {error_msg}")

            # Create failure visualization
            failure_path = self.output_dir / f"task_{task_id:02d}_FAILED_api_selection.png"
            self.env.visualize_failure(
                save_path=str(failure_path),
                waypoint_positions=waypoint_positions,
                error_stage="API Selection",
                error_message=f"{error_msg}\nCheck Stage 1 prompt and response for details."
            )

            return result

        result.selected_apis = selected_apis
        print(f"✓ Selected APIs: {selected_apis}")

        # Stage 2: Code Generation with Feedback Loop
        print(f"\n{'─'*70}")
        print("STAGE 2: CODE GENERATION & EXECUTION")
        print(f"{'─'*70}")

        messages = None
        for round_num in range(1, self.max_feedback_rounds + 1):
            print(f"\n--- Round {round_num}/{self.max_feedback_rounds} ---")

            # Generate code
            code, messages = self._stage2_generate_code(
                task_description,
                selected_apis,
                waypoint_positions,
                task_id,
                round_num,
                seed,
                messages
            )

            if not code:
                error_msg = f"Round {round_num}: Failed to generate code"
                result.error_log.append(error_msg)
                continue

            result.generated_code = code
            result.num_rounds = round_num

            # Execute code
            path, error_info = self._execute_generated_code(
                code,
                waypoint_positions,
                task_id,
                round_num
            )

            if path is not None:
                # Success!
                result.success = True
                result.final_path = path
                result.path_length = self._compute_path_length(path)
                result.execution_time = time.time() - start_time

                # Create enhanced success visualization
                vis_file = self.output_dir / f"task_{task_id:02d}_SUCCESS.png"
                path_info = {
                    'path_length': result.path_length,
                    'waypoints': len(path),
                    'apis': selected_apis
                }
                self.env.visualize_path(
                    path,
                    save_path=str(vis_file),
                    waypoint_positions=waypoint_positions,
                    title=f"Task {task_id}: SUCCESS (Round {round_num})",
                    show_waypoint_labels=True,
                    path_info=path_info
                )

                print(f"\n✓✓✓ TASK {task_id} SUCCEEDED on round {round_num}! ✓✓✓")
                print(f"Path length: {result.path_length:.2f}m")
                print(f"Total time: {result.execution_time:.2f}s")
                return result
            else:
                # Failed - provide feedback for next round
                error_msg = f"Round {round_num}: {error_info}"
                result.error_log.append(error_msg)
                print(f"✗ {error_info}")

                if round_num < self.max_feedback_rounds:
                    feedback = self._create_feedback_prompt(error_info, code)
                    messages.append({"role": "user", "content": feedback})

        # All rounds exhausted - create failure visualization
        result.execution_time = time.time() - start_time

        failure_path = self.output_dir / f"task_{task_id:02d}_FAILED_execution.png"
        error_summary = "\n".join(result.error_log[-3:]) if result.error_log else "Unknown error"
        self.env.visualize_failure(
            save_path=str(failure_path),
            waypoint_positions=waypoint_positions,
            error_stage="Code Execution",
            error_message=f"Failed after {result.num_rounds} rounds.\n\nLast errors:\n{error_summary}"
        )

        print(f"\n✗✗✗ TASK {task_id} FAILED after {result.num_rounds} rounds ✗✗✗")
        return result

    def _stage1_select_apis(
        self,
        task_description: str,
        waypoint_positions: Dict[str, Tuple[float, float]],
        task_id: int,
        seed: int
    ) -> List[str]:
        """Stage 1: Select planning APIs."""
        # Get available locations for context
        locations = self.env.get_available_locations()

        # Create prompt
        prompt = create_stage1_prompt(task_description, locations)

        # Save prompt
        prompt_file = self.output_dir / f"task_{task_id:02d}_stage1_prompt.txt"
        with open(prompt_file, 'w') as f:
            f.write(prompt)

        # Call LLM
        try:
            response = self._call_llm(prompt, seed)

            # Save response
            response_file = self.output_dir / f"task_{task_id:02d}_stage1_response.txt"
            with open(response_file, 'w') as f:
                f.write(response)

            # Parse API selection
            selected_apis = self._parse_api_list(response)

            if not selected_apis:
                print("⚠ Could not parse API list, using default: ['astar']")
                selected_apis = ['astar']

            return selected_apis

        except Exception as e:
            print(f"✗ Stage 1 error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _stage2_generate_code(
        self,
        task_description: str,
        selected_apis: List[str],
        waypoint_positions: Dict[str, Tuple[float, float]],
        task_id: int,
        round_num: int,
        seed: int,
        messages: Optional[List] = None
    ) -> Tuple[Optional[str], List]:
        """Stage 2: Generate Python code."""
        env_info = self.env.get_env_info()

        # Create prompt
        if messages is None:
            prompt = create_stage2_prompt(
                task_description,
                selected_apis,
                waypoint_positions,
                env_info
            )
            messages = [{"role": "system", "content": "You are an expert Python programmer for robotics path planning."}]
        else:
            # Continuing conversation with feedback
            prompt = messages[-1]['content']  # Last message should be feedback

        # Save prompt
        prompt_file = self.output_dir / f"task_{task_id:02d}_r{round_num-1}_prompt.txt"
        with open(prompt_file, 'w') as f:
            f.write(prompt)

        # Call LLM
        try:
            response, messages = self._call_llm_with_history(prompt, seed, messages)

            # Save response
            response_file = self.output_dir / f"task_{task_id:02d}_r{round_num-1}_response.txt"
            with open(response_file, 'w') as f:
                f.write(response)

            # Extract code
            code = self._extract_code_from_response(response)

            if code:
                # Save code
                code_file = self.output_dir / f"task_{task_id:02d}_r{round_num-1}_code.py"
                with open(code_file, 'w') as f:
                    f.write(code)
                print(f"  ✓ Generated code ({len(code)} chars)")
            else:
                print(f"  ✗ Could not extract code from response")

            return code, messages

        except Exception as e:
            print(f"✗ Stage 2 error: {e}")
            traceback.print_exc()
            return None, messages

    def _execute_generated_code(
        self,
        code: str,
        waypoint_positions: Dict[str, Tuple[float, float]],
        task_id: int,
        round_num: int
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Execute generated code and return path or error."""
        try:
            # Load function from code
            func = self._load_function_from_code(code, "find_path")

            if func is None:
                return None, "Failed to load find_path function"

            # Execute function
            print(f"  Executing find_path()...")
            path = func(self.env, waypoint_positions)

            # Validate path
            if path is None:
                return None, "Function returned None"

            if not isinstance(path, np.ndarray):
                return None, f"Function returned {type(path)}, expected np.ndarray"

            if path.ndim != 2 or path.shape[1] != 2:
                return None, f"Path has wrong shape {path.shape}, expected (N, 2)"

            if len(path) < 2:
                return None, f"Path too short: {len(path)} waypoints"

            print(f"  ✓ Path generated: {len(path)} waypoints")

            # Note: Final visualization is created in synthesize_and_execute on success
            # Intermediate round visualizations can be added here if needed

            return path, None

        except Exception as e:
            error_info = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            return None, error_info

    def _load_function_from_code(self, code: str, func_name: str):
        """Dynamically load function from code string."""
        try:
            # Add necessary sys.path entries
            nov3_dir = str(Path(__file__).parent)
            if nov3_dir not in sys.path:
                sys.path.insert(0, nov3_dir)

            # Create module
            spec = importlib.util.spec_from_loader("generated_module", loader=None)
            module = importlib.util.module_from_spec(spec)

            # Execute code in module namespace
            exec(code, module.__dict__)

            # Get function
            func = getattr(module, func_name, None)
            return func

        except Exception as e:
            print(f"  ✗ Load error: {e}")
            traceback.print_exc()
            return None

    def _call_llm(self, prompt: str, seed: int) -> str:
        """Call LLM API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in robotics path planning."},
                    {"role": "user", "content": prompt}
                ],
                seed=seed,
                temperature=0.1,
                max_tokens=4096
            )
            return response.choices[0].message.content
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                print("\n" + "="*70)
                print("❌ OPENAI API QUOTA EXCEEDED")
                print("="*70)
                print("Your OpenAI API key has exceeded its quota.")
                print("Please:")
                print("  1. Check your billing at: https://platform.openai.com/account/billing")
                print("  2. Add credits or upgrade your plan")
                print("  3. Or use a different API key")
                print("="*70)
            raise

    def _call_llm_with_history(self, prompt: str, seed: int, messages: List) -> Tuple[str, List]:
        """Call LLM with conversation history."""
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            seed=seed,
            temperature=0.1,
            max_tokens=4096
        )

        response_text = response.choices[0].message.content
        messages.append({"role": "assistant", "content": response_text})

        return response_text, messages

    def _parse_api_list(self, response: str) -> List[str]:
        """Parse API list from LLM response."""
        try:
            # Look for ANSWER=['api1', 'api2']
            match = re.search(r"ANSWER\s*=\s*(\[[^\]]*\])", response, re.IGNORECASE)
            if match:
                api_list = ast.literal_eval(match.group(1))
                return [api.lower() for api in api_list]

            # Fallback: look for code block with ANSWER
            if "```" in response:
                code_blocks = re.findall(r'```(?:plaintxt|python|answer)?\n(.*?)\n```', response, re.DOTALL)
                for block in code_blocks:
                    match = re.search(r"ANSWER\s*=\s*(\[[^\]]*\])", block)
                    if match:
                        api_list = ast.literal_eval(match.group(1))
                        return [api.lower() for api in api_list]

            return []

        except Exception as e:
            print(f"  ⚠ Parse error: {e}")
            return []

    def _extract_code_from_response(self, response: str) -> Optional[str]:
        """Extract Python code from LLM response."""
        try:
            # Look for ```python code block
            pattern = r'```python\n(.*?)\n```'
            matches = re.findall(pattern, response, re.DOTALL)

            if matches:
                code = matches[0]

                # Ensure imports
                if "import numpy as np" not in code:
                    code = "import numpy as np\n" + code

                return code

            return None

        except Exception as e:
            print(f"  ⚠ Extract error: {e}")
            return None

    def _create_feedback_prompt(self, error_info: str, previous_code: str) -> str:
        """Create feedback prompt for next iteration."""
        return f"""The previous code failed with the following error:

```error
{error_info[:1000]}
```

Previous code:
```python
{previous_code[:2000]}
```

Please fix the error and generate corrected code. Common issues:
1. Make sure to handle numpy array concatenation properly (use np.vstack or np.concatenate)
2. Ensure path is returned as (N, 2) numpy array
3. Check that all imported functions exist
4. Validate inputs before using them

Generate the corrected `find_path()` function:
"""

    def _compute_path_length(self, path: np.ndarray) -> float:
        """Compute total path length."""
        if len(path) < 2:
            return 0.0
        diffs = np.diff(path, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        return float(np.sum(distances))


if __name__ == "__main__":
    print("="*70)
    print("LLM CODE SYNTHESIZER TEST")
    print("="*70)

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠ OPENAI_API_KEY environment variable not set")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    # Create environment
    nov3_dir = Path(__file__).parent
    env = create_nov3_planning_env(str(nov3_dir))

    # Create synthesizer
    output_dir = nov3_dir / "synthesized_code"
    synthesizer = LLMCodeSynthesizer(
        env=env,
        output_dir=str(output_dir),
        max_feedback_rounds=3
    )

    # Test on Task 1
    task_desc = "Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room"
    waypoints = ['refrigerator', 'kitchen', 'coffee_table', 'living_room']

    result = synthesizer.synthesize_and_execute(
        task_id=1,
        task_description=task_desc,
        waypoint_names=waypoints,
        seed=42
    )

    # Print results
    print(f"\n{'='*70}")
    print("SYNTHESIS RESULT")
    print(f"{'='*70}")
    print(f"Success: {result.success}")
    print(f"Rounds: {result.num_rounds}")
    print(f"Selected APIs: {result.selected_apis}")
    if result.final_path is not None:
        print(f"Path length: {result.path_length:.2f}m")
        print(f"Path waypoints: {len(result.final_path)}")
    print(f"Execution time: {result.execution_time:.2f}s")
    if result.error_log:
        print(f"\nErrors:")
        for err in result.error_log:
            print(f"  - {err[:200]}")
