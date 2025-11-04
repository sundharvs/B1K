#!/usr/bin/env python3
"""
Interactive Map Annotation Tool v2 - Hierarchical with Dynamic Creation

Organize locations hierarchically (rooms contain objects/furniture) and
dynamically create new items on-the-fly.

Usage:
    python3 interactive_annotator_v2.py

Controls:
    - Left click: Add annotation for current item
    - Right click: Remove nearest annotation
    - 'n': Next item / 'p': Previous item
    - 'r': Switch to room selection mode
    - 'a': Add new item (enter name in console)
    - 's': Save to JSON / 'q': Quit
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.patches as mpatches

class HierarchicalAnnotator:
    """Interactive tool for annotating map locations with hierarchical structure"""

    # Define hierarchical structure
    ROOM_STRUCTURE = {
        "kitchen": {
            "type": "room",
            "contains": ["refrigerator", "kitchen_cabinet", "water_glass", "pan", "saucepot",
                        "light_switch_kitchen", "bottle_1", "bottle_2"]
        },
        "living_room": {
            "type": "room",
            "contains": ["coffee_table", "fireplace", "lawn_chair_1", "lawn_chair_2",
                        "wheelbarrow", "light_switch_living_room", "firewood_1", "firewood_2", "firewood_3"]
        },
        "bedroom": {
            "type": "room",
            "contains": ["bed", "blanket", "moving_box", "light_switch_bedroom"]
        },
        "garage": {
            "type": "room",
            "contains": ["car", "sack", "tomato", "milk_carton"]
        },
        "garden": {
            "type": "room",
            "contains": ["lawn", "recycling_bin", "plywood_1", "plywood_2", "plywood_3"]
        },
        "laundry_room": {
            "type": "room",
            "contains": ["hamper", "washing_machine"]
        },
        "corridor": {
            "type": "room",
            "contains": ["light_switch_corridor", "paper_1", "paper_2", "paper_3"]
        },
        "driveway": {
            "type": "room",
            "contains": ["newspaper"]
        },
        "outside": {
            "type": "room",
            "contains": ["mailbox", "mail"]
        }
    }

    # Item type mapping
    ITEM_TYPES = {
        # Rooms
        "kitchen": "room",
        "living_room": "room",
        "bedroom": "room",
        "garage": "room",
        "garden": "room",
        "laundry_room": "room",
        "corridor": "room",
        "driveway": "room",
        "outside": "room",
        "lawn": "area",

        # Furniture & Fixtures
        "refrigerator": "furniture",
        "coffee_table": "furniture",
        "fireplace": "furniture",
        "bed": "furniture",
        "kitchen_cabinet": "furniture",

        # Containers
        "mailbox": "container",
        "car": "container",
        "hamper": "container",
        "washing_machine": "container",
        "recycling_bin": "container",
        "moving_box": "container",

        # Objects (everything else)
    }

    def __init__(self, map_image_path: str, output_path: str = "annotations_hierarchical.json"):
        self.map_image_path = Path(map_image_path)
        self.output_path = Path(output_path)

        # Load image
        self.map_image = plt.imread(self.map_image_path)

        # Build flat list for navigation
        self.items = []
        self.item_to_room = {}  # Maps item -> parent room

        for room_name, room_info in self.ROOM_STRUCTURE.items():
            self.items.append(room_name)
            for item in room_info["contains"]:
                self.items.append(item)
                self.item_to_room[item] = room_name

        # Current item index
        self.current_idx = 0

        # Mode: 'navigate' or 'create'
        self.mode = 'navigate'
        self.creating_for_room = None  # When creating, which room to add to

        # Annotations: hierarchical structure
        # {
        #   "rooms": {
        #     "kitchen": {
        #       "position": {"x": ..., "y": ...},
        #       "objects": {
        #         "refrigerator": {"x": ..., "y": ..., "type": "furniture"},
        #         ...
        #       }
        #     }
        #   }
        # }
        self.annotations = {"rooms": {}}

        # Try to load existing annotations
        self._load_annotations()

        # Matplotlib setup
        self.fig, self.ax = plt.subplots(figsize=(18, 13))
        self.fig.canvas.manager.set_window_title('Hierarchical Map Annotator v2')

        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        # Initialize display
        self._update_display()

    def _load_annotations(self):
        """Load existing annotations if file exists"""
        if self.output_path.exists():
            try:
                with open(self.output_path, 'r') as f:
                    self.annotations = json.load(f)

                # Count total annotations
                total = len(self.annotations.get("rooms", {}))
                for room_data in self.annotations.get("rooms", {}).values():
                    total += len(room_data.get("objects", {}))

                print(f"Loaded {total} existing annotations from {self.output_path}")
            except Exception as e:
                print(f"Could not load annotations: {e}")
                self.annotations = {"rooms": {}}

    def _save_annotations(self):
        """Save annotations to JSON"""
        with open(self.output_path, 'w') as f:
            json.dump(self.annotations, f, indent=2)

        # Count total
        total = len(self.annotations.get("rooms", {}))
        for room_data in self.annotations.get("rooms", {}).values():
            total += len(room_data.get("objects", {}))

        print(f"Saved {total} annotations to {self.output_path}")

    def _get_current_item(self) -> str:
        """Get current item name"""
        return self.items[self.current_idx]

    def _get_item_type(self, item_name: str) -> str:
        """Get type of item"""
        return self.ITEM_TYPES.get(item_name, "object")

    def _is_room(self, item_name: str) -> bool:
        """Check if item is a room"""
        return item_name in self.ROOM_STRUCTURE

    def _get_annotation(self, item_name: str) -> Optional[Dict]:
        """Get annotation for item (room or object)"""
        if self._is_room(item_name):
            return self.annotations["rooms"].get(item_name)
        else:
            # It's an object, find its room
            parent_room = self.item_to_room.get(item_name)
            if parent_room and parent_room in self.annotations["rooms"]:
                return self.annotations["rooms"][parent_room].get("objects", {}).get(item_name)
        return None

    def _set_annotation(self, item_name: str, x: float, y: float):
        """Set annotation for item"""
        item_type = self._get_item_type(item_name)

        if self._is_room(item_name):
            # It's a room
            if item_name not in self.annotations["rooms"]:
                self.annotations["rooms"][item_name] = {
                    "position": {"x": x, "y": y},
                    "type": "room",
                    "objects": {}
                }
            else:
                self.annotations["rooms"][item_name]["position"] = {"x": x, "y": y}
        else:
            # It's an object/furniture
            parent_room = self.item_to_room.get(item_name, self.creating_for_room)

            if parent_room is None:
                print(f"Warning: No parent room for {item_name}")
                return

            if parent_room not in self.annotations["rooms"]:
                self.annotations["rooms"][parent_room] = {
                    "position": None,
                    "type": "room",
                    "objects": {}
                }

            if "objects" not in self.annotations["rooms"][parent_room]:
                self.annotations["rooms"][parent_room]["objects"] = {}

            self.annotations["rooms"][parent_room]["objects"][item_name] = {
                "x": x,
                "y": y,
                "type": item_type
            }

    def _count_annotations(self) -> Tuple[int, int]:
        """Count completed annotations (rooms, objects)"""
        room_count = sum(1 for room_data in self.annotations.get("rooms", {}).values()
                        if room_data.get("position") is not None)

        object_count = 0
        for room_data in self.annotations.get("rooms", {}).values():
            object_count += len(room_data.get("objects", {}))

        return room_count, object_count

    def _get_color_for_item(self, item_name: str) -> str:
        """Get color for item based on type"""
        item_type = self._get_item_type(item_name)
        colors = {
            "room": 'cyan',
            "area": 'lightblue',
            "furniture": 'yellow',
            "container": 'orange',
            "object": 'lime'
        }
        return colors.get(item_type, 'white')

    def _update_display(self):
        """Update the display with current state"""
        self.ax.clear()

        # Show map
        self.ax.imshow(self.map_image, origin='upper')

        # Get image dimensions
        height, width = self.map_image.shape[:2]

        # Plot all annotations
        for room_name, room_data in self.annotations.get("rooms", {}).items():
            # Plot room position if exists
            room_pos = room_data.get("position")
            if room_pos:
                x, y = room_pos['x'], room_pos['y']
                color = 'cyan'

                # Circle for room
                circle = Circle((x, y), radius=20, color=color, alpha=0.5, linewidth=2, edgecolor='white')
                self.ax.add_patch(circle)

                # Room name
                is_current = (room_name == self._get_current_item())
                fontsize = 13 if is_current else 9
                fontweight = 'bold' if is_current else 'normal'

                self.ax.text(x, y - 30, room_name,
                           color='white', fontsize=fontsize, fontweight=fontweight,
                           ha='center', va='bottom',
                           bbox=dict(boxstyle='round,pad=0.4', facecolor=color, alpha=0.8,
                                   edgecolor='white' if is_current else 'none', linewidth=2))

            # Plot objects in this room
            for obj_name, obj_data in room_data.get("objects", {}).items():
                x, y = obj_data['x'], obj_data['y']
                obj_type = obj_data.get('type', 'object')
                color = self._get_color_for_item(obj_name)

                # Circle for object
                radius = 12
                circle = Circle((x, y), radius=radius, color=color, alpha=0.6, linewidth=2, edgecolor='white')
                self.ax.add_patch(circle)

                # Object name
                is_current = (obj_name == self._get_current_item())
                fontsize = 11 if is_current else 7
                fontweight = 'bold' if is_current else 'normal'

                self.ax.text(x, y - 18, obj_name,
                           color='white', fontsize=fontsize, fontweight=fontweight,
                           ha='center', va='bottom',
                           bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.7,
                                   edgecolor='white' if is_current else 'none', linewidth=2))

        # Highlight current item if already annotated
        current_item = self._get_current_item()
        current_annotation = self._get_annotation(current_item)

        if current_annotation:
            if self._is_room(current_item):
                x, y = current_annotation['position']['x'], current_annotation['position']['y']
            else:
                x, y = current_annotation['x'], current_annotation['y']

            # Draw a larger circle around current item
            circle = Circle((x, y), radius=30, color='red', alpha=0.3, linewidth=3,
                          edgecolor='red', linestyle='--', fill=False)
            self.ax.add_patch(circle)

        # Instructions
        room_count, obj_count = self._count_annotations()
        total_items = len(self.items)
        progress = f"{self.current_idx + 1}/{total_items}"

        current_item = self._get_current_item()
        item_type = self._get_item_type(current_item)
        parent_room = self.item_to_room.get(current_item, "N/A")

        if self.mode == 'navigate':
            mode_str = "NAVIGATE MODE"
            if self._is_room(current_item):
                context_str = f"Type: {item_type.upper()}"
            else:
                context_str = f"Type: {item_type} | Room: {parent_room}"
        else:
            mode_str = "CREATE MODE"
            context_str = f"Creating in: {self.creating_for_room or 'None'}"

        instructions = (
            f"MODE: {mode_str}\n"
            f"CURRENT: {current_item} ({progress})\n"
            f"{context_str}\n"
            f"Progress: {room_count} rooms, {obj_count} objects\n\n"
            f"Controls:\n"
            f"  Left Click: Annotate | Right Click: Remove\n"
            f"  'n': Next | 'p': Previous | 'u': Next unannotated\n"
            f"  'r': Select room for new items\n"
            f"  'a': Add new item (enter name)\n"
            f"  's': Save | 'q': Quit"
        )

        self.ax.text(10, height - 10, instructions,
                    color='white', fontsize=10, fontweight='bold',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='black', alpha=0.85))

        # Legend
        legend_elements = [
            mpatches.Patch(color='cyan', label='Rooms', alpha=0.6),
            mpatches.Patch(color='yellow', label='Furniture', alpha=0.6),
            mpatches.Patch(color='orange', label='Containers', alpha=0.6),
            mpatches.Patch(color='lime', label='Objects', alpha=0.6),
        ]
        self.ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis('off')

        plt.tight_layout()
        self.fig.canvas.draw()

    def on_click(self, event):
        """Handle mouse click events"""
        if event.inaxes != self.ax:
            return

        x, y = event.xdata, event.ydata

        if event.button == 1:  # Left click - add annotation
            if self.mode == 'navigate':
                current_item = self._get_current_item()
                self._set_annotation(current_item, x, y)

                if self._is_room(current_item):
                    print(f"✓ Annotated room '{current_item}' at ({x:.1f}, {y:.1f})")
                else:
                    parent = self.item_to_room.get(current_item, 'unknown')
                    print(f"✓ Annotated '{current_item}' in {parent} at ({x:.1f}, {y:.1f})")

                # Auto-advance to next unannotated item
                self._advance_to_next_unannotated()

            self._update_display()

        elif event.button == 3:  # Right click - remove nearest annotation
            # Find nearest annotation
            min_dist = float('inf')
            nearest_item = None
            nearest_is_room = False

            # Check rooms
            for room_name, room_data in self.annotations.get("rooms", {}).items():
                room_pos = room_data.get("position")
                if room_pos:
                    dist = np.sqrt((room_pos['x'] - x)**2 + (room_pos['y'] - y)**2)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_item = room_name
                        nearest_is_room = True

            # Check objects
            for room_name, room_data in self.annotations.get("rooms", {}).items():
                for obj_name, obj_data in room_data.get("objects", {}).items():
                    dist = np.sqrt((obj_data['x'] - x)**2 + (obj_data['y'] - y)**2)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_item = (room_name, obj_name)
                        nearest_is_room = False

            if nearest_item and min_dist < 30:  # Within 30 pixels
                if nearest_is_room:
                    self.annotations["rooms"][nearest_item]["position"] = None
                    print(f"✗ Removed room '{nearest_item}'")
                else:
                    room_name, obj_name = nearest_item
                    del self.annotations["rooms"][room_name]["objects"][obj_name]
                    print(f"✗ Removed '{obj_name}' from {room_name}")

                self._update_display()

    def on_key(self, event):
        """Handle keyboard events"""
        if event.key == 'n':  # Next item
            self.current_idx = (self.current_idx + 1) % len(self.items)
            print(f"Current: {self._get_current_item()}")
            self._update_display()

        elif event.key == 'p':  # Previous item
            self.current_idx = (self.current_idx - 1) % len(self.items)
            print(f"Current: {self._get_current_item()}")
            self._update_display()

        elif event.key == 'u':  # Skip to next unannotated
            self._advance_to_next_unannotated()
            self._update_display()

        elif event.key == 's':  # Save
            self._save_annotations()

        elif event.key == 'q':  # Quit
            if len(self.annotations.get("rooms", {})) > 0:
                print("\nSaving before quit...")
                self._save_annotations()
            plt.close(self.fig)

        elif event.key == 'r':  # Select room for creation
            self._select_room_for_creation()

        elif event.key == 'a':  # Add new item
            self._add_new_item()

    def _select_room_for_creation(self):
        """Select which room to add new items to"""
        print("\n" + "="*60)
        print("SELECT ROOM FOR NEW ITEMS")
        print("="*60)

        rooms = list(self.ROOM_STRUCTURE.keys())
        for i, room in enumerate(rooms):
            print(f"{i+1}. {room}")

        print("\nEnter room number (or 'c' to cancel): ", end='', flush=True)
        choice = input().strip()

        if choice.lower() == 'c':
            print("Cancelled")
            return

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(rooms):
                self.creating_for_room = rooms[idx]
                print(f"✓ Selected room: {self.creating_for_room}")
            else:
                print("Invalid room number")
        except ValueError:
            print("Invalid input")

    def _add_new_item(self):
        """Add a new item dynamically"""
        if not self.creating_for_room:
            print("\n⚠ Please select a room first (press 'r')")
            return

        print("\n" + "="*60)
        print(f"ADD NEW ITEM TO: {self.creating_for_room}")
        print("="*60)
        print("Item type: 1=Object, 2=Furniture, 3=Container")
        print("Enter choice: ", end='', flush=True)
        type_choice = input().strip()

        type_map = {'1': 'object', '2': 'furniture', '3': 'container'}
        item_type = type_map.get(type_choice, 'object')

        print(f"Enter item name: ", end='', flush=True)
        item_name = input().strip()

        if not item_name:
            print("Cancelled")
            return

        # Add to structure
        if item_name not in self.items:
            self.items.append(item_name)
            self.item_to_room[item_name] = self.creating_for_room
            self.ITEM_TYPES[item_name] = item_type

            # Update room structure
            if self.creating_for_room in self.ROOM_STRUCTURE:
                self.ROOM_STRUCTURE[self.creating_for_room]["contains"].append(item_name)

            # Jump to new item
            self.current_idx = self.items.index(item_name)

            print(f"✓ Added '{item_name}' ({item_type}) to {self.creating_for_room}")
            print(f"✓ Now click on the map to place it")

            self._update_display()
        else:
            print(f"⚠ Item '{item_name}' already exists")

    def _advance_to_next_unannotated(self):
        """Advance to next item that hasn't been annotated"""
        start_idx = self.current_idx
        while True:
            self.current_idx = (self.current_idx + 1) % len(self.items)
            if self._get_annotation(self._get_current_item()) is None:
                break
            if self.current_idx == start_idx:
                print("✓ All items have been annotated!")
                break

    def run(self):
        """Run the interactive annotator"""
        print("\n" + "="*70)
        print("HIERARCHICAL MAP ANNOTATOR V2")
        print("="*70)
        print(f"Map: {self.map_image_path}")
        print(f"Output: {self.output_path}")
        print(f"Total items: {len(self.items)}")
        room_count, obj_count = self._count_annotations()
        print(f"Already annotated: {room_count} rooms, {obj_count} objects")
        print("="*70)
        print("\nStarting interactive mode...")
        print("Press 'a' to add new items, 'r' to select room context")
        print("Close the window or press 'q' to quit.\n")

        plt.show()

        # Final save on exit
        if len(self.annotations.get("rooms", {})) > 0:
            self._save_annotations()
            room_count, obj_count = self._count_annotations()
            print(f"\n✓ Final save: {room_count} rooms, {obj_count} objects")


if __name__ == "__main__":
    import sys

    # Paths
    script_dir = Path(__file__).parent
    map_path = script_dir / "dan_nov3_test_floor.png"
    output_path = script_dir / "map_annotations_hierarchical.json"

    if not map_path.exists():
        print(f"Error: Map image not found at {map_path}")
        sys.exit(1)

    # Create and run annotator
    annotator = HierarchicalAnnotator(
        map_image_path=str(map_path),
        output_path=str(output_path)
    )

    annotator.run()
