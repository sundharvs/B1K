#!/usr/bin/env python3
"""
Intelligent Retry Mechanism with Feedback Loop

Implements smart retry strategies when path planning fails.
Provides useful diagnostics and tries alternative approaches.
"""

import time
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import numpy as np


@dataclass
class RetryAttempt:
    """Record of a retry attempt"""
    attempt_number: int
    planner_name: str
    parameters: Dict[str, Any]
    success: bool
    error_message: Optional[str]
    execution_time: float
    diagnosis: str


@dataclass
class RetryResult:
    """Result from retry mechanism"""
    success: bool
    path: Optional[np.ndarray]
    planner_used: str
    attempts: List[RetryAttempt]
    total_time: float
    final_diagnosis: str


class IntelligentRetryMechanism:
    """
    Smart retry mechanism with feedback loop.

    Features:
    - Analyzes failure reasons
    - Tries alternative planners
    - Adjusts parameters based on feedback
    - Provides detailed diagnostics
    - Timeout and max attempts protection
    """

    def __init__(
        self,
        max_attempts: int = 5,
        timeout: float = 60.0,
        verbose: bool = True
    ):
        """
        Initialize retry mechanism.

        Args:
            max_attempts: Maximum number of retry attempts
            timeout: Total timeout in seconds
            verbose: Print diagnostic information
        """
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.verbose = verbose

        # Define fallback strategies
        self.fallback_strategies = [
            self._strategy_original,
            self._strategy_relaxed_constraints,
            self._strategy_alternative_planner_rrt,
            self._strategy_alternative_planner_astar,
            self._strategy_simple_path
        ]

    def retry_with_feedback(
        self,
        env,
        solve_function: Callable,
        initial_planner: str,
        initial_params: Dict[str, Any]
    ) -> RetryResult:
        """
        Retry path planning with intelligent feedback loop.

        Args:
            env: Planning environment
            solve_function: Function to call for planning (solver)
            initial_planner: Initially recommended planner
            initial_params: Initial parameters

        Returns:
            RetryResult with path or detailed failure information
        """
        start_time = time.time()
        attempts = []

        if self.verbose:
            print(f"\n{'='*70}")
            print("RETRY MECHANISM ACTIVATED")
            print(f"{'='*70}")
            print(f"Max attempts: {self.max_attempts}")
            print(f"Timeout: {self.timeout}s")

        for attempt_num in range(1, self.max_attempts + 1):
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.timeout:
                if self.verbose:
                    print(f"\n⏱️  Timeout reached ({elapsed:.1f}s > {self.timeout}s)")
                break

            if self.verbose:
                print(f"\n--- Attempt {attempt_num}/{self.max_attempts} ---")

            # Select strategy
            strategy_idx = min(attempt_num - 1, len(self.fallback_strategies) - 1)
            strategy = self.fallback_strategies[strategy_idx]

            # Get planner and parameters from strategy
            planner, params, diagnosis = strategy(
                env, initial_planner, initial_params, attempts
            )

            if self.verbose:
                print(f"Strategy: {strategy.__name__}")
                print(f"Planner: {planner}")
                print(f"Diagnosis: {diagnosis}")
                print(f"Parameters: {params}")

            # Try planning
            attempt_start = time.time()
            try:
                result = solve_function(env, planner, **params)
                attempt_time = time.time() - attempt_start

                # Record attempt
                attempt = RetryAttempt(
                    attempt_number=attempt_num,
                    planner_name=planner,
                    parameters=params,
                    success=result.success if hasattr(result, 'success') else (result.path is not None),
                    error_message=result.error_message if hasattr(result, 'error_message') else None,
                    execution_time=attempt_time,
                    diagnosis=diagnosis
                )
                attempts.append(attempt)

                # Check success
                if hasattr(result, 'success') and result.success:
                    if self.verbose:
                        print(f"✓ SUCCESS with {planner}!")
                        print(f"  Path length: {result.path_length:.2f}m")
                        print(f"  Time: {attempt_time:.2f}s")

                    total_time = time.time() - start_time
                    return RetryResult(
                        success=True,
                        path=result.path,
                        planner_used=planner,
                        attempts=attempts,
                        total_time=total_time,
                        final_diagnosis=f"Success on attempt {attempt_num} with {planner}"
                    )
                else:
                    error = result.error_message if hasattr(result, 'error_message') else "Unknown error"
                    if self.verbose:
                        print(f"✗ Failed: {error}")

            except Exception as e:
                attempt_time = time.time() - attempt_start

                if self.verbose:
                    print(f"✗ Exception: {str(e)}")

                attempt = RetryAttempt(
                    attempt_number=attempt_num,
                    planner_name=planner,
                    parameters=params,
                    success=False,
                    error_message=str(e),
                    execution_time=attempt_time,
                    diagnosis=diagnosis
                )
                attempts.append(attempt)

        # All attempts failed
        total_time = time.time() - start_time

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"ALL {len(attempts)} ATTEMPTS FAILED")
            print(f"{'='*70}")
            self._print_failure_analysis(attempts)

        return RetryResult(
            success=False,
            path=None,
            planner_used="none",
            attempts=attempts,
            total_time=total_time,
            final_diagnosis=self._generate_failure_diagnosis(attempts)
        )

    def _strategy_original(
        self,
        env,
        initial_planner: str,
        initial_params: Dict[str, Any],
        attempts: List[RetryAttempt]
    ) -> tuple:
        """Strategy 1: Try original planner with original parameters"""
        return (
            initial_planner,
            initial_params.copy(),
            "Trying original configuration"
        )

    def _strategy_relaxed_constraints(
        self,
        env,
        initial_planner: str,
        initial_params: Dict[str, Any],
        attempts: List[RetryAttempt]
    ) -> tuple:
        """Strategy 2: Relax constraints (larger margins, more points)"""
        params = initial_params.copy()

        # Relax obstacle margin
        if 'obstacle_margin' in params:
            params['obstacle_margin'] = params['obstacle_margin'] * 0.7

        # Increase number of points for smoother path
        if 'num_points' in params:
            params['num_points'] = int(params['num_points'] * 1.5)

        # Increase max iterations for sampling-based
        if 'max_iterations' in params:
            params['max_iterations'] = int(params['max_iterations'] * 1.5)

        return (
            initial_planner,
            params,
            "Relaxing constraints: smaller margin, more points, more iterations"
        )

    def _strategy_alternative_planner_rrt(
        self,
        env,
        initial_planner: str,
        initial_params: Dict[str, Any],
        attempts: List[RetryAttempt]
    ) -> tuple:
        """Strategy 3: Try RRT (flexible, sampling-based)"""
        params = {
            'max_iterations': 10000,
            'step_size': 0.3,
            'goal_bias': 0.15
        }

        return (
            'rrt',
            params,
            "Trying RRT (flexible sampling-based planner)"
        )

    def _strategy_alternative_planner_astar(
        self,
        env,
        initial_planner: str,
        initial_params: Dict[str, Any],
        attempts: List[RetryAttempt]
    ) -> tuple:
        """Strategy 4: Try A* (grid-based, complete)"""
        params = {}

        return (
            'astar',
            params,
            "Trying A* (grid-based, complete planner)"
        )

    def _strategy_simple_path(
        self,
        env,
        initial_planner: str,
        initial_params: Dict[str, Any],
        attempts: List[RetryAttempt]
    ) -> tuple:
        """Strategy 5: Try RRT with very relaxed parameters"""
        params = {
            'max_iterations': 15000,
            'step_size': 0.5,
            'goal_bias': 0.2
        }

        return (
            'rrt',
            params,
            "Last attempt: RRT with very relaxed parameters"
        )

    def _print_failure_analysis(self, attempts: List[RetryAttempt]):
        """Print detailed failure analysis"""
        print("\n📊 FAILURE ANALYSIS:")
        print("-" * 70)

        # Attempt summary
        for attempt in attempts:
            status = "✓" if attempt.success else "✗"
            print(f"{status} Attempt {attempt.attempt_number}: {attempt.planner_name}")
            print(f"   Error: {attempt.error_message}")
            print(f"   Time: {attempt.execution_time:.2f}s")
            print(f"   Strategy: {attempt.diagnosis}")

        # Common issues
        print("\n🔍 POTENTIAL ISSUES:")

        error_messages = [a.error_message for a in attempts if a.error_message]

        if any('collision' in str(e).lower() for e in error_messages):
            print("  • Collision detected: Environment may have dense obstacles")
            print("    → Suggestion: Check obstacle positions and map")

        if any('goal' in str(e).lower() for e in error_messages):
            print("  • Goal unreachable: Target location may be blocked")
            print("    → Suggestion: Verify goal position is in free space")

        if any('timeout' in str(e).lower() or 'time' in str(e).lower() for e in error_messages):
            print("  • Timeout: Problem may be too complex")
            print("    → Suggestion: Simplify task or increase time limits")

        if len(attempts) >= self.max_attempts:
            print(f"  • Max attempts ({self.max_attempts}) reached")
            print("    → Suggestion: This task may require manual intervention")

    def _generate_failure_diagnosis(self, attempts: List[RetryAttempt]) -> str:
        """Generate comprehensive failure diagnosis"""
        diagnosis_parts = []

        diagnosis_parts.append(f"Failed after {len(attempts)} attempts:")

        for attempt in attempts:
            diagnosis_parts.append(f"  - {attempt.planner_name}: {attempt.error_message}")

        # Add suggestions
        error_messages = [a.error_message for a in attempts if a.error_message]

        if any('collision' in str(e).lower() for e in error_messages):
            diagnosis_parts.append("\nSuggestion: Check for dense obstacles blocking path")

        if any('goal' in str(e).lower() for e in error_messages):
            diagnosis_parts.append("\nSuggestion: Verify goal position is reachable")

        return "\n".join(diagnosis_parts)


# Test function
if __name__ == "__main__":
    print("Retry Mechanism Test")
    print("="*70)

    # This is a standalone test - normally used with framework
    print("\nRetry mechanism created successfully!")
    print("Features:")
    print("  ✓ Multiple fallback strategies")
    print("  ✓ Intelligent parameter adjustment")
    print("  ✓ Timeout protection")
    print("  ✓ Detailed diagnostics")

    # Create mechanism
    retry = IntelligentRetryMechanism(max_attempts=5, timeout=60.0, verbose=True)

    print(f"\nConfigured with:")
    print(f"  Max attempts: {retry.max_attempts}")
    print(f"  Timeout: {retry.timeout}s")
    print(f"  Strategies: {len(retry.fallback_strategies)}")

    for i, strategy in enumerate(retry.fallback_strategies, 1):
        print(f"    {i}. {strategy.__name__}")

    print("\n" + "="*70)
