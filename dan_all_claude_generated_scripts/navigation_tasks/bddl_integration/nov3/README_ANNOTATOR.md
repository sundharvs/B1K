# Interactive Map Annotator

Tool for annotating locations and objects on your custom floor plan for the 12 navigation tasks.

## Quick Start

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/nov3/
python3 interactive_annotator.py
```

## How to Use

### Controls

- **Left Click**: Place annotation for the current item at clicked location
- **Right Click**: Remove the nearest annotation (must be within 30 pixels)
- **'n' key**: Go to next item
- **'p' key**: Go to previous item
- **'u' key**: Jump to next unannotated item
- **'s' key**: Save progress to JSON
- **'q' key**: Quit (automatically saves)

### Workflow

1. **Launch the tool** - A window will open showing your floor plan
2. **Read the current item** - Shown at bottom-left (e.g., "CURRENT: [Rooms] kitchen")
3. **Click on the map** - Left-click where that item should be located
4. **Automatically advances** - Tool moves to next unannotated item
5. **Repeat** - Continue until all items are annotated
6. **Save** - Press 's' to save or 'q' to quit (auto-saves)

### Visual Guide

- **Cyan dots** = Rooms
- **Yellow dots** = Furniture & Fixtures
- **Orange dots** = Containers & Storage
- **Green dots** = Objects
- **Red dashed circle** = Current item (if already annotated)

### Items to Annotate (46 total)

#### Rooms (8)
- kitchen, living_room, garage, garden, corridor, driveway, bedroom, laundry_room

#### Furniture & Fixtures (5)
- refrigerator, coffee_table, fireplace, bed, kitchen_cabinet

#### Containers & Storage (6)
- mailbox, car, hamper, washing_machine, recycling_bin, moving_box

#### Objects (27)
- bottle_1, bottle_2, mail, sack, tomato, milk_carton, newspaper
- lawn_chair_1, lawn_chair_2, wheelbarrow
- plywood_1, plywood_2, plywood_3
- water_glass
- paper_1, paper_2, paper_3
- firewood_1, firewood_2, firewood_3
- pan, saucepot, blanket
- light_switch_kitchen, light_switch_living_room, light_switch_bedroom, light_switch_corridor

## Output

Annotations are saved to `map_annotations.json` with format:

```json
{
  "kitchen": {
    "x": 542.3,
    "y": 1137.8,
    "category": "Rooms"
  },
  "refrigerator": {
    "x": 736.1,
    "y": 1154.2,
    "category": "Furniture & Fixtures"
  },
  ...
}
```

## Tips

- **Zoom in/out**: Use matplotlib toolbar buttons if needed
- **Progress tracking**: Bottom-left shows "Completed: X/46"
- **Resume anytime**: Tool loads existing annotations on startup
- **Fix mistakes**: Right-click near an annotation to remove it, then re-click
- **Auto-save**: Progress saved every time you quit with 'q'
