#!/usr/bin/env python3
"""
Advanced BDDL to Natural Language Converter

This script demonstrates direct usage of the low-level parsing functions
for more control over the conversion process.
"""

import sys
import os

# Add BDDL module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bddl'))

from bddl.parsing import (
    parse_problem,
    parse_domain,
    gen_natural_language_condition,
    gen_natural_language_conditions,
    nlterm
)


def advanced_convert_from_file(bddl_file_path):
    """
    Advanced conversion using low-level parsing functions.

    This demonstrates how to work directly with parsed conditions
    for more control over the conversion process.

    Args:
        bddl_file_path (str): Path to BDDL file

    Returns:
        dict: Detailed parsing and conversion results
    """
    # Read BDDL file content
    with open(bddl_file_path, 'r') as f:
        bddl_content = f.read()

    # Parse domain (get simulator name)
    domain_name, *__ = parse_domain("omnigibson")

    # Parse the problem with predefined content
    problem_name, parsed_objects, parsed_initial, parsed_goal = parse_problem(
        behavior_activity=None,
        activity_definition=0,
        domain_name=domain_name,
        predefined_problem=bddl_content
    )

    # Generate natural language for each condition individually
    # Note: gen_natural_language_condition returns a generator, so we need to join it
    initial_nl = []
    for condition in parsed_initial:
        nl_condition = ''.join(list(gen_natural_language_condition(condition)))
        initial_nl.append(nl_condition)

    goal_nl = []
    for condition in parsed_goal:
        nl_condition = ''.join(list(gen_natural_language_condition(condition)))
        goal_nl.append(nl_condition)

    return {
        'problem_name': problem_name,
        'objects': parsed_objects,
        'parsed_initial': parsed_initial,
        'parsed_goal': parsed_goal,
        'initial_nl': initial_nl,
        'goal_nl': goal_nl
    }


def demonstrate_parsing_details(results):
    """
    Display detailed parsing information including both
    parsed structures and natural language.
    """
    print("=" * 80)
    print("ADVANCED BDDL PARSING DETAILS")
    print("=" * 80)
    print(f"\nProblem Name: {results['problem_name']}")

    print("\n" + "-" * 80)
    print("PARSED INITIAL CONDITIONS (Raw Structure):")
    print("-" * 80)
    for i, condition in enumerate(results['parsed_initial'], 1):
        print(f"{i}. {condition}")
        print(f"   Natural Language: {results['initial_nl'][i-1]}")
        print()

    print("-" * 80)
    print("PARSED GOAL CONDITIONS (Raw Structure):")
    print("-" * 80)
    for i, condition in enumerate(results['parsed_goal'], 1):
        print(f"{i}. {condition}")
        print(f"   Natural Language: {results['goal_nl'][i-1]}")
        print()


def demonstrate_custom_bddl():
    """
    Demonstrate parsing a custom BDDL string (not from file).
    This is useful for dynamically generated tasks.
    """
    custom_bddl = """
(define (problem custom_task-0)
    (:domain omnigibson)

    (:objects
        table.n.01_1 - table.n.01
        apple.n.01_1 - apple.n.01
        bowl.n.01_1 - bowl.n.01
        agent.n.01_1 - agent.n.01
    )

    (:init
        (ontop apple.n.01_1 table.n.01_1)
        (ontop bowl.n.01_1 table.n.01_1)
    )

    (:goal
        (and
            (inside apple.n.01_1 bowl.n.01_1)
        )
    )
)
"""

    print("\n" + "=" * 80)
    print("CUSTOM BDDL EXAMPLE")
    print("=" * 80)
    print("\nBDDL Input:")
    print(custom_bddl)

    # Parse domain
    domain_name, *__ = parse_domain("omnigibson")

    # Parse custom problem
    problem_name, parsed_objects, parsed_initial, parsed_goal = parse_problem(
        behavior_activity=None,
        activity_definition=0,
        domain_name=domain_name,
        predefined_problem=custom_bddl
    )

    # Convert to natural language
    initial_nl = gen_natural_language_conditions(parsed_initial)
    goal_nl = gen_natural_language_conditions(parsed_goal)

    print("\n" + "-" * 80)
    print("Parsed Results:")
    print("-" * 80)
    print(f"Problem: {problem_name}")
    print(f"\nObjects: {parsed_objects}")

    print("\nInitial Conditions (Natural Language):")
    for condition in initial_nl:
        print(f"  • {condition}")

    print("\nGoal Conditions (Natural Language):")
    for condition in goal_nl:
        print(f"  • {condition}")


def demonstrate_term_conversion():
    """
    Demonstrate how object terms are converted to natural language.
    """
    print("\n" + "=" * 80)
    print("TERM CONVERSION EXAMPLES")
    print("=" * 80)

    examples = [
        "?table.n.01_1",
        "kettle.n.01_1",
        "?cooked__water.n.01_1",
        "cabinet.n.01_2",
    ]

    print("\nShowing how BDDL terms are converted to natural language:")
    print("-" * 80)
    for term in examples:
        nl_term = nlterm(term)
        print(f"{term:30s} → {nl_term}")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        # Convert file provided as command line argument
        bddl_file = sys.argv[1]
        if os.path.exists(bddl_file):
            results = advanced_convert_from_file(bddl_file)
            demonstrate_parsing_details(results)
        else:
            print(f"Error: File not found: {bddl_file}", file=sys.stderr)
            sys.exit(1)
    else:
        # Run demonstrations
        print("Running demonstration examples...")
        print("(Provide a BDDL file path as argument to parse a specific file)")

        # Show term conversion
        demonstrate_term_conversion()

        # Show custom BDDL parsing
        demonstrate_custom_bddl()

        print("\n" + "=" * 80)
        print("USAGE EXAMPLES")
        print("=" * 80)
        print("\nTo parse a specific BDDL file:")
        print("  python advanced_bddl_converter.py path/to/file.bddl")
        print("\nExample:")
        print("  python advanced_bddl_converter.py ../bddl/bddl/activity_definitions/boil_water/problem0.bddl")
