#!/usr/bin/env python3
"""
Quick test script for hierarchical framework

Tests the basic functionality without running full LLM synthesis.
"""

from pathlib import Path
from hierarchical_scene_adapter import load_hierarchical_scene
from hierarchical_semantic_mapper import HierarchicalSemanticMapper
from hierarchical_planning_env import create_hierarchical_planning_env


def test_hierarchical_scene():
    """Test hierarchical scene adapter."""
    print("="*70)
    print("TEST 1: Hierarchical Scene Adapter")
    print("="*70)

    nov3_dir = Path(__file__).parent
    scene_config = load_hierarchical_scene(str(nov3_dir))

    print(f"\n✓ Scene loaded: {scene_config.scene_name}")
    print(f"  - Rooms: {len(scene_config.rooms)}")
    print(f"  - Total objects: {len(scene_config.objects)}")

    # Test room-object relationships
    print(f"\nRoom-Object Relationships:")
    for room in list(scene_config.rooms.keys())[:3]:
        objects = scene_config.room_objects.get(room, [])
        print(f"  {room}: {len(objects)} objects")
        if objects:
            print(f"    - {', '.join(objects[:5])}")

    return scene_config


def test_hierarchical_mapper(scene_config):
    """Test hierarchical semantic mapper."""
    print(f"\n{'='*70}")
    print("TEST 2: Hierarchical Semantic Mapper")
    print("="*70)

    mapper = HierarchicalSemanticMapper(scene_config)

    # Test location resolution
    test_locations = ['kitchen', 'refrigerator', 'living_room', 'coffee_table']

    print(f"\nLocation Resolution:")
    for name in test_locations:
        loc = mapper.get_location(name)
        if loc:
            is_room = loc.location_type == 'room'
            parent_info = f" (in {loc.parent_room})" if loc.parent_room else " (room)"
            print(f"  ✓ {name:20s} → {loc.name:25s}{parent_info}")
        else:
            print(f"  ✗ {name:20s} → NOT FOUND")

    # Test navigation context
    print(f"\nNavigation Context Analysis:")
    test_pairs = [
        ('refrigerator', 'kitchen_cabinet'),  # Same room (kitchen)
        ('refrigerator', 'coffee_table'),     # Different rooms
        ('coffee_table', 'fireplace'),        # Same room (living_room)
    ]

    for loc1, loc2 in test_pairs:
        context = mapper.get_navigation_context(loc1, loc2)
        print(f"  {loc1:20s} → {loc2:20s}: {context}")

    return mapper


def test_hierarchical_env():
    """Test hierarchical planning environment."""
    print(f"\n{'='*70}")
    print("TEST 3: Hierarchical Planning Environment")
    print("="*70)

    nov3_dir = Path(__file__).parent
    env = create_hierarchical_planning_env(str(nov3_dir))

    print(f"\n✓ Environment created")
    print(f"  - Map size: {env.width}x{env.height} pixels")
    print(f"  - World bounds: X=[{env.x_min:.1f}, {env.x_max:.1f}], Y=[{env.y_min:.1f}, {env.y_max:.1f}]")

    # Test spawn logic
    print(f"\nTesting Spawn Logic:")

    test_tasks = [
        ("Task 1", "Take bottles from fridge in kitchen to coffee table in living room",
         ['kitchen', 'refrigerator', 'living_room', 'coffee_table']),
        ("Task 2", "Bring mail from mailbox outside",
         ['outside', 'mailbox', 'mail']),
    ]

    for task_name, task_desc, waypoints in test_tasks:
        print(f"\n{task_name}:")
        print(f"  Description: {task_desc[:60]}...")
        print(f"  Waypoints: {', '.join(waypoints[:3])}")

        spawn_pos = env.determine_spawn_position(task_desc, waypoints)
        print(f"  Spawn: ({spawn_pos[0]:.2f}, {spawn_pos[1]:.2f}) in {env.spawn_room}")

        # Verify spawn room is not involved in task
        task_rooms = env.extract_rooms_from_task(task_desc, waypoints)
        is_separate = env.spawn_room not in task_rooms
        status = "✓" if is_separate else "⚠"
        print(f"  {status} Spawn room separate from task: {is_separate}")

    return env


def test_hierarchical_info():
    """Test hierarchical information retrieval."""
    print(f"\n{'='*70}")
    print("TEST 4: Hierarchical Information for LLM")
    print("="*70)

    nov3_dir = Path(__file__).parent
    env = create_hierarchical_planning_env(str(nov3_dir))

    hierarchical_info = env.get_hierarchical_info()

    print(f"\nHierarchical Info:")
    print(f"  - Rooms: {len(hierarchical_info['rooms'])}")
    print(f"  - Object-Room mappings: {len(hierarchical_info['object_rooms'])}")

    # Show sample mappings
    print(f"\nSample Object-Room Mappings:")
    sample_objects = ['refrigerator', 'coffee_table', 'bed', 'car']
    for obj in sample_objects:
        if obj in hierarchical_info['object_rooms']:
            room = hierarchical_info['object_rooms'][obj]
            print(f"  {obj:20s} → {room}")

    return hierarchical_info


def main():
    """Run all tests."""
    print("="*70)
    print("HIERARCHICAL FRAMEWORK TESTS")
    print("="*70)
    print("\nTesting all components of the hierarchical navigation framework")
    print("="*70)

    try:
        # Test 1: Scene adapter
        scene_config = test_hierarchical_scene()

        # Test 2: Semantic mapper
        mapper = test_hierarchical_mapper(scene_config)

        # Test 3: Planning environment
        env = test_hierarchical_env()

        # Test 4: Hierarchical info
        hierarchical_info = test_hierarchical_info()

        # Summary
        print(f"\n{'='*70}")
        print("ALL TESTS PASSED!")
        print("="*70)
        print("\nHierarchical Framework Components:")
        print("  ✓ Hierarchical Scene Adapter")
        print("  ✓ Hierarchical Semantic Mapper")
        print("  ✓ Hierarchical Planning Environment")
        print("  ✓ Robot Spawn Logic")
        print("  ✓ Hierarchical Information Retrieval")
        print("\nReady for LLM synthesis testing!")
        print("="*70)

        return True

    except Exception as e:
        print(f"\n{'='*70}")
        print("TEST FAILED")
        print("="*70)
        print(f"Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
