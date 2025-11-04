# Interactive Map Annotator v2 - Hierarchical with Dynamic Creation

Enhanced annotation tool with hierarchical room organization and ability to dynamically create new items.

## Quick Start

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/nov3/
python3 interactive_annotator_v2.py
```

## Key Features

### ✨ Hierarchical Organization
- Rooms contain objects/furniture
- Clear parent-child relationships
- Organized JSON output

### ➕ Dynamic Item Creation
- Add new rooms on-the-fly
- Add new objects/furniture to any room
- No need to pre-define everything

### 🎨 Visual Hierarchy
- **Large cyan circles** = Rooms
- **Smaller colored dots** = Objects (furniture/containers/objects)
- Objects visually grouped with their parent rooms

## Controls

### Navigation
- **Left Click**: Annotate current item at clicked location
- **Right Click**: Remove nearest annotation (within 30px)
- **'n' key**: Next item
- **'p' key**: Previous item
- **'u' key**: Jump to next unannotated item
- **'s' key**: Save progress to JSON
- **'q' key**: Quit (auto-saves)

### Dynamic Creation
- **'r' key**: Select room for adding new items (shows menu in console)
- **'a' key**: Add new item (prompts for type and name in console)

## Workflow

### Basic Annotation
1. Launch tool → Window opens with floor plan
2. Current item shown at bottom-left (e.g., "CURRENT: kitchen")
3. Left-click on map to place item
4. Tool auto-advances to next item
5. Continue until all items annotated

### Adding New Items
1. Press **'r'** → Console shows room list
2. Type room number (e.g., "1" for kitchen) + Enter
3. Press **'a'** → Console asks for item type and name
4. Type: 1=Object, 2=Furniture, 3=Container + Enter
5. Type item name (e.g., "plate") + Enter
6. Click on map to place the new item
7. Item saved to JSON under selected room

## Hierarchical Structure

Items are organized by room:

```
kitchen/
  ├── refrigerator (furniture)
  ├── kitchen_cabinet (furniture)
  ├── water_glass (object)
  ├── bottle_1 (object)
  └── bottle_2 (object)

living_room/
  ├── coffee_table (furniture)
  ├── fireplace (furniture)
  └── firewood_1 (object)

garage/
  ├── car (container)
  └── sack (object)

...
```

## Pre-Defined Items

### Rooms (9)
- kitchen, living_room, bedroom, garage, garden, laundry_room, corridor, driveway, outside

### Kitchen
- refrigerator, kitchen_cabinet, water_glass, pan, saucepot, light_switch_kitchen, bottle_1, bottle_2

### Living Room
- coffee_table, fireplace, lawn_chair_1, lawn_chair_2, wheelbarrow, light_switch_living_room, firewood_1/2/3

### Bedroom
- bed, blanket, moving_box, light_switch_bedroom

### Garage
- car, sack, tomato, milk_carton

### Garden
- lawn (area), recycling_bin, plywood_1/2/3

### Laundry Room
- hamper, washing_machine

### Corridor
- light_switch_corridor, paper_1/2/3

### Driveway
- newspaper

### Outside
- mailbox, mail

## Output Format

Saved to `map_annotations_hierarchical.json`:

```json
{
  "rooms": {
    "kitchen": {
      "position": {"x": 542.3, "y": 1137.8},
      "type": "room",
      "objects": {
        "refrigerator": {
          "x": 736.1,
          "y": 1154.2,
          "type": "furniture"
        },
        "bottle_1": {
          "x": 750.0,
          "y": 1160.0,
          "type": "object"
        }
      }
    },
    "living_room": {
      "position": {"x": 1200.5, "y": 800.2},
      "type": "room",
      "objects": {
        "coffee_table": {
          "x": 1180.3,
          "y": 820.7,
          "type": "furniture"
        }
      }
    }
  }
}
```

## Tips

### Efficient Workflow
1. **Annotate rooms first** - Press 'u' to skip through and place all rooms
2. **Then annotate objects** - Continue through objects within each room
3. **Add missing items** - Use 'r' + 'a' to add items you realize you need

### Best Practices
- **Room placement**: Click on the center/main area of each room
- **Object placement**: Click on actual object locations (not just room centers)
- **Use right-click** to fix mistakes immediately
- **Save frequently** with 's' key
- **Console interaction**: Watch console for prompts when using 'r' or 'a'

### Color Guide
- **Cyan** = Rooms/Areas
- **Yellow** = Furniture (beds, tables, cabinets)
- **Orange** = Containers (mailbox, car, bins, machines)
- **Lime** = Objects (bottles, papers, tools)

## Example Session

```bash
$ python3 interactive_annotator_v2.py

# 1. Annotate kitchen room
[Click in kitchen area]
✓ Annotated room 'kitchen' at (542.3, 1137.8)

# 2. Annotate refrigerator in kitchen
[Click on fridge location]
✓ Annotated 'refrigerator' in kitchen at (736.1, 1154.2)

# 3. Need to add a plate - press 'r'
SELECT ROOM FOR NEW ITEMS
1. kitchen
2. living_room
...
Enter room number: 1
✓ Selected room: kitchen

# 4. Press 'a' to add new item
ADD NEW ITEM TO: kitchen
Item type: 1=Object, 2=Furniture, 3=Container
Enter choice: 1
Enter item name: plate
✓ Added 'plate' (object) to kitchen
✓ Now click on the map to place it

# 5. Click to place plate
[Click on plate location]
✓ Annotated 'plate' in kitchen at (780.5, 1140.0)

# 6. Save and continue
[Press 's']
Saved 2 rooms, 3 objects to map_annotations_hierarchical.json
```

## Advantages Over v1

| Feature | v1 | v2 |
|---------|----|----|
| Organization | Flat list | Hierarchical (rooms→objects) |
| Add new items | ❌ No | ✅ Yes |
| Room context | ❌ No | ✅ Yes |
| Output structure | Flat JSON | Nested JSON |
| Visual grouping | ❌ No | ✅ Yes |
| Flexibility | Fixed items only | Unlimited items |

## Troubleshooting

**Q: Console not showing prompts for 'r' or 'a'?**
A: Make sure to look at the terminal/console window, not just the plot window

**Q: Can I add a new room?**
A: Yes! Currently rooms are pre-defined, but you can edit `ROOM_STRUCTURE` in the code or select an existing room to add items to

**Q: Item disappeared?**
A: Use right-click near where it was to check for removal, or check console for save confirmations

**Q: Want to reorganize which room an object belongs to?**
A: Right-click to remove it, press 'r' to select new room, press 'a' to re-add it with new parent
