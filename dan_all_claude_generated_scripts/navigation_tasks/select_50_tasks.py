#!/usr/bin/env python3
"""
Select 50 diverse navigation-heavy tasks from the full list.
"""

# My original 10 tasks
ORIGINAL_10 = [
    'bringing_water',
    'bringing_in_mail',
    'carrying_in_groceries',
    'bringing_laundry',
    'bringing_newspaper_in',
    'carrying_out_garden_furniture',
    'bringing_in_wood',
    'bringing_glass_to_recycling',
    'bringing_paper_to_recycling',  # Note: This one might not have 2+ rooms
    'bringing_in_kindling',
]

# Read the full list
with open('navigation_tasks_names_only.txt', 'r') as f:
    all_nav_tasks = [line.strip() for line in f if line.strip()]

print(f"Total navigation-heavy tasks found: {len(all_nav_tasks)}")
print(f"Original 10 tasks: {len(ORIGINAL_10)}")

# Remove original tasks from the list if they're there
remaining_tasks = [t for t in all_nav_tasks if t not in ORIGINAL_10]
print(f"Remaining tasks after removing originals: {len(remaining_tasks)}")

# Curate 40 more diverse tasks
# Prioritize:
# 1. Tasks with multiple rooms (3+)
# 2. Different action types (bringing, carrying, cleaning, putting_away, etc.)
# 3. Diverse room combinations

# Load full details to see room counts
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bddl'))
from bddl.activity import Conditions

def get_room_count(activity):
    try:
        conds = Conditions(activity, 0, "omnigibson")
        rooms = set()
        for cond in conds.parsed_initial_conditions:
            if isinstance(cond, list) and len(cond) >= 3 and cond[0] == 'inroom':
                rooms.add(cond[2])
        return len(rooms)
    except:
        return 0

# Manually curate based on the list - prioritize diverse and interesting tasks
ADDITIONAL_40 = [
    # High room count tasks (3+)
    'turning_out_all_lights_before_sleep',  # 7 rooms - very navigation heavy
    'unpacking_moving_van',  # 4 rooms
    'clean_the_exterior_of_your_garage',  # 3 rooms
    'clean_your_house_after_a_wild_party',  # 3 rooms
    'cleaning_barbecue_grill',  # 3 rooms
    'cleaning_camper_or_RV',  # 3 rooms
    'cleaning_the_hot_tub',  # 3 rooms
    'cleaning_the_pool',  # 3 rooms
    'collecting_dishes_from_around_house',  # 3 rooms
    'prepare_sea_salt_soak',  # 3 rooms
    'wash_a_leotard',  # 3 rooms

    # Carrying/bringing tasks (2 rooms)
    'carrying_water',  # kitchen -> bathroom
    'bottling_wine',  # kitchen -> dining_room
    'boxing_food_after_dinner',  # kitchen -> dining_room

    # Changing/maintaining tasks
    'changing_dogs_water',  # living_room -> kitchen
    'changing_light_bulbs',  # bedroom -> dining_room
    'chlorinating_the_pool',  # garden -> bathroom

    # Cleaning tasks (diverse rooms)
    'clean_a_computer_monitor',  # computer_lab -> bathroom
    'clean_a_flat_panel_monitor',  # office -> bathroom
    'clean_a_gravestone',  # garden -> bathroom
    'clean_a_kitchen_table',  # kitchen -> dining_room
    'clean_a_longboard',  # kitchen -> garden
    'clean_a_mattress',  # bedroom -> bathroom
    'clean_a_sauna',  # sauna -> bathroom
    'clean_cement',  # garage -> garden
    'clean_piano_keys',  # living_room -> utility_room
    'clean_place_mats',  # dining_room -> utility_room
    'clean_skateboard_bearings',  # bedroom -> bathroom
    'clean_up_after_a_dinner_party',  # kitchen -> dining_room
    'clean_wine_glasses',  # kitchen -> bar
    'clean_your_goal_keeper_gloves',  # kitchen -> bathroom
    'clean_your_kitty_litter_box',  # bedroom -> bathroom

    # Cleaning specific items
    'cleaning_carpets',  # corridor -> utility_room
    'cleaning_garage',  # storage_room -> garage
    'cleaning_high_chair',  # kitchen -> dining_room
    'cleaning_shoes',  # bedroom -> bathroom
    'cleaning_sneakers',  # living_room -> kitchen
    'cleaning_vehicles',  # garage -> bathroom
    'cleaning_windows',  # living_room -> kitchen

    # Putting away tasks
    'putting_away_toys',  # Check rooms
]

# Check if we have these tasks in our list
available_additional = [t for t in ADDITIONAL_40 if t in remaining_tasks]

print(f"\nSelected {len(available_additional)} additional tasks")

# If we need more, add from remaining
if len(available_additional) < 40:
    needed = 40 - len(available_additional)
    # Add more from remaining, avoiding duplicates
    extra = [t for t in remaining_tasks if t not in available_additional][:needed]
    available_additional.extend(extra)

# Final 50
FINAL_50 = ORIGINAL_10 + available_additional[:40]

print(f"\nFinal task count: {len(FINAL_50)}")

# Save the final 50
with open('selected_50_navigation_tasks.txt', 'w') as f:
    f.write("# Selected 50 Navigation-Heavy BDDL Tasks\n\n")
    f.write("## Original 10 Tasks\n\n")
    for i, task in enumerate(ORIGINAL_10, 1):
        f.write(f"{i}. {task}\n")

    f.write("\n## Additional 40 Tasks\n\n")
    for i, task in enumerate(available_additional[:40], 11):
        f.write(f"{i}. {task}\n")

print("\nSaved to: selected_50_navigation_tasks.txt")

# Also save just the names for processing
with open('final_50_task_names.txt', 'w') as f:
    for task in FINAL_50:
        f.write(f"{task}\n")

print("Task names saved to: final_50_task_names.txt")

# Print summary
print("\n" + "=" * 80)
print("SUMMARY OF 50 SELECTED TASKS")
print("=" * 80)
for i, task in enumerate(FINAL_50, 1):
    print(f"{i:3d}. {task}")
