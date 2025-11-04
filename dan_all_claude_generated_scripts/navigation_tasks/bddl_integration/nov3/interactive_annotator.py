#!/usr/bin/env python3
"""
Interactive Map Annotation Tool

Click on the map to annotate locations and objects for navigation tasks.
Outputs a JSON file with all coordinates.

Usage:
    python3 interactive_annotator.py

Controls:
    - Left click: Add annotation for current item
    - Right click: Remove nearest annotation
    - 'n': Next item
    - 'p': Previous item
    - 's': Save to JSON
    - 'q': Quit (with save prompt)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.patches as mpatches

class InteractiveAnnotator:
    """Interactive tool for annotating map locations"""

    # Define all items to annotate, organized by category
    ANNOTATION_ITEMS = {
        "Rooms": [
            "kitchen",
            "living_room",
            "garage",
            "garden",
            "corridor",
            "driveway",
            "bedroom",
            "laundry_room"
        ],
        "Furniture & Fixtures": [
            "refrigerator",
            "coffee_table",
            "fireplace",
            "bed",
            "kitchen_cabinet"
        ],
        "Containers & Storage": [
            "mailbox",
            "car",
            "hamper",
            "washing_machine",
            "recycling_bin",
            "moving_box"
        ],
        "Objects": [
            "bottle_1",
            "bottle_2",
            "mail",
            "sack",
            "tomato",
            "milk_carton",
            "newspaper",
            "lawn_chair_1",
            "lawn_chair_2",
            "wheelbarrow",
            "plywood_1",
            "plywood_2",
            "plywood_3",
            "water_glass",
            "paper_1",
            "paper_2",
            "paper_3",
            "firewood_1",
            "firewood_2",
            "firewood_3",
            "pan",
            "saucepot",
            "blanket",
            "light_switch_kitchen",
            "light_switch_living_room",
            "light_switch_bedroom",
            "light_switch_corridor"
        ]
    }

    def __init__(self, map_image_path: str, output_path: str = "annotations.json"):
        self.map_image_path = Path(map_image_path)
        self.output_path = Path(output_path)

        # Load image
        self.map_image = plt.imread(self.map_image_path)

        # Create flat list of all items with category info
        self.items = []
        self.item_categories = {}
        for category, items in self.ANNOTATION_ITEMS.items():
            for item in items:
                self.items.append(item)
                self.item_categories[item] = category

        # Current item index
        self.current_idx = 0

        # Annotations: {item_name: {"x": x, "y": y, "category": category}}
        self.annotations = {}

        # Try to load existing annotations
        self._load_annotations()

        # Matplotlib setup
        self.fig, self.ax = plt.subplots(figsize=(16, 12))
        self.fig.canvas.manager.set_window_title('Interactive Map Annotator')

        # Plot circles for annotations
        self.circles = []

        # Text annotations
        self.texts = []

        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        # Instructions text
        self.instruction_text = None

        # Initialize display
        self._update_display()

    def _load_annotations(self):
        """Load existing annotations if file exists"""
        if self.output_path.exists():
            try:
                with open(self.output_path, 'r') as f:
                    self.annotations = json.load(f)
                print(f"Loaded {len(self.annotations)} existing annotations from {self.output_path}")
            except Exception as e:
                print(f"Could not load annotations: {e}")

    def _save_annotations(self):
        """Save annotations to JSON"""
        with open(self.output_path, 'w') as f:
            json.dump(self.annotations, f, indent=2)
        print(f"Saved {len(self.annotations)} annotations to {self.output_path}")

    def _get_current_item(self) -> str:
        """Get current item name"""
        return self.items[self.current_idx]

    def _update_display(self):
        """Update the display with current state"""
        self.ax.clear()

        # Show map
        self.ax.imshow(self.map_image, origin='upper')

        # Get image dimensions
        height, width = self.map_image.shape[:2]

        # Plot all annotations
        colors = {
            "Rooms": 'cyan',
            "Furniture & Fixtures": 'yellow',
            "Containers & Storage": 'orange',
            "Objects": 'lime'
        }

        for item_name, data in self.annotations.items():
            x, y = data['x'], data['y']
            category = data.get('category', 'Objects')
            color = colors.get(category, 'white')

            # Circle
            circle = Circle((x, y), radius=15, color=color, alpha=0.6, linewidth=2, edgecolor='white')
            self.ax.add_patch(circle)

            # Label
            is_current = (item_name == self._get_current_item())
            fontsize = 12 if is_current else 8
            fontweight = 'bold' if is_current else 'normal'

            self.ax.text(x, y - 20, item_name,
                        color='white', fontsize=fontsize, fontweight=fontweight,
                        ha='center', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7))

        # Highlight current item if already annotated
        current_item = self._get_current_item()
        if current_item in self.annotations:
            data = self.annotations[current_item]
            x, y = data['x'], data['y']
            # Draw a larger circle around current item
            circle = Circle((x, y), radius=25, color='red', alpha=0.3, linewidth=3,
                          edgecolor='red', linestyle='--', fill=False)
            self.ax.add_patch(circle)

        # Instructions
        current_category = self.item_categories[current_item]
        progress = f"{self.current_idx + 1}/{len(self.items)}"
        completed = len(self.annotations)

        instructions = (
            f"CURRENT: [{current_category}] {current_item} ({progress})\n"
            f"Completed: {completed}/{len(self.items)}\n\n"
            f"Controls:\n"
            f"  Left Click: Annotate current item\n"
            f"  Right Click: Remove nearest annotation\n"
            f"  'n': Next item  |  'p': Previous item\n"
            f"  's': Save  |  'q': Quit"
        )

        self.ax.text(10, height - 10, instructions,
                    color='white', fontsize=11, fontweight='bold',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='black', alpha=0.8))

        # Legend
        legend_elements = [
            mpatches.Patch(color=colors['Rooms'], label='Rooms', alpha=0.6),
            mpatches.Patch(color=colors['Furniture & Fixtures'], label='Furniture', alpha=0.6),
            mpatches.Patch(color=colors['Containers & Storage'], label='Containers', alpha=0.6),
            mpatches.Patch(color=colors['Objects'], label='Objects', alpha=0.6),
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
            current_item = self._get_current_item()
            category = self.item_categories[current_item]

            self.annotations[current_item] = {
                'x': float(x),
                'y': float(y),
                'category': category
            }

            print(f"✓ Annotated '{current_item}' at ({x:.1f}, {y:.1f})")

            # Auto-advance to next unannotated item
            self._advance_to_next_unannotated()

            self._update_display()

        elif event.button == 3:  # Right click - remove nearest annotation
            if not self.annotations:
                return

            # Find nearest annotation
            min_dist = float('inf')
            nearest_item = None

            for item_name, data in self.annotations.items():
                dist = np.sqrt((data['x'] - x)**2 + (data['y'] - y)**2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_item = item_name

            if nearest_item and min_dist < 30:  # Within 30 pixels
                del self.annotations[nearest_item]
                print(f"✗ Removed annotation for '{nearest_item}'")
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

        elif event.key == 's':  # Save
            self._save_annotations()

        elif event.key == 'q':  # Quit
            if len(self.annotations) > 0:
                print("\nSaving before quit...")
                self._save_annotations()
            plt.close(self.fig)

        elif event.key == 'u':  # Skip to next unannotated
            self._advance_to_next_unannotated()
            self._update_display()

    def _advance_to_next_unannotated(self):
        """Advance to next item that hasn't been annotated"""
        start_idx = self.current_idx
        while True:
            self.current_idx = (self.current_idx + 1) % len(self.items)
            if self._get_current_item() not in self.annotations:
                break
            if self.current_idx == start_idx:
                # All items annotated
                print("✓ All items have been annotated!")
                break

    def run(self):
        """Run the interactive annotator"""
        print("\n" + "="*70)
        print("INTERACTIVE MAP ANNOTATOR")
        print("="*70)
        print(f"Map: {self.map_image_path}")
        print(f"Output: {self.output_path}")
        print(f"Total items: {len(self.items)}")
        print(f"Already annotated: {len(self.annotations)}")
        print("="*70)
        print("\nStarting interactive mode...")
        print("Close the window or press 'q' to quit.\n")

        plt.show()

        # Final save on exit
        if len(self.annotations) > 0:
            self._save_annotations()
            print(f"\n✓ Final save: {len(self.annotations)}/{len(self.items)} items annotated")


if __name__ == "__main__":
    import sys

    # Paths
    script_dir = Path(__file__).parent
    map_path = script_dir / "dan_nov3_test_floor.png"
    output_path = script_dir / "map_annotations.json"

    if not map_path.exists():
        print(f"Error: Map image not found at {map_path}")
        sys.exit(1)

    # Create and run annotator
    annotator = InteractiveAnnotator(
        map_image_path=str(map_path),
        output_path=str(output_path)
    )

    annotator.run()
