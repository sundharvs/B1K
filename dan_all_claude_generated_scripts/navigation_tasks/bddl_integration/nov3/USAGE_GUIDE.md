# Quick Usage Guide

## Which Version Should I Use?

### Use **V2** (Hierarchical) - RECOMMENDED ✅
```bash
python3 interactive_annotator_v2.py
```
**Best for**: Your 12 navigation tasks with multi-room activities

**Key Features**:
- Objects organized by room
- Add new items dynamically (press 'r' then 'a')
- Better for navigation planning
- Output: `map_annotations_hierarchical.json`

### Use **V1** (Flat) 
```bash
python3 interactive_annotator.py
```
**Best for**: Simple coordinate lookups

**Features**:
- Flat list of all items
- Pre-defined items only
- Output: `map_annotations.json`

---

## Quick Start with V2

### 1. Launch
```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/nov3/
python3 interactive_annotator_v2.py
```

### 2. Annotate Items
- Window shows floor plan with instructions
- Left-click on map to place current item
- Tool auto-advances to next item

### 3. Add Missing Items (Optional)
```
Press 'r' → Select room (e.g., "1" for kitchen)
Press 'a' → Choose type (1=Object, 2=Furniture, 3=Container)
         → Type name (e.g., "plate")
         → Click map to place
```

### 4. Save
```
Press 's' → Saves to map_annotations_hierarchical.json
Press 'q' → Quit (auto-saves)
```

---

## Example Output Structure

```json
{
  "rooms": {
    "kitchen": {
      "position": {"x": 542.3, "y": 1137.8},
      "type": "room",
      "objects": {
        "refrigerator": {"x": 736.1, "y": 1154.2, "type": "furniture"},
        "bottle_1": {"x": 750.0, "y": 1160.0, "type": "object"}
      }
    }
  }
}
```

---

## Full Documentation

- **V2 Detailed Guide**: `README_ANNOTATOR_V2.md`
- **V1 Guide**: `README_ANNOTATOR.md`
- **Format Comparison**: `OUTPUT_FORMAT_COMPARISON.md`

---

## Quick Commands Reference

| Action | Key |
|--------|-----|
| Annotate current item | Left Click |
| Remove annotation | Right Click |
| Next item | n |
| Previous item | p |
| Next unannotated | u |
| Select room | r |
| Add new item | a |
| Save | s |
| Quit | q |

---

## Your Tasks Summary

You need to annotate locations for **12 navigation tasks**:

1. Move bottles: kitchen → living_room
2. Bring mail: mailbox → living_room  
3. Groceries: garage/car → kitchen
4. Laundry: hamper → washing_machine
5. Newspaper: driveway → living_room
6. Furniture out: living_room → garden
7. Plywood: garden → corridor
8. Glass recycling: kitchen → garden/bin
9. Paper recycling: floor → bin
10. Firewood: driveway → living_room/fireplace
11. Lights: all rooms
12. Unpacking: moving_box → kitchen + bedroom

**Recommended**: Use V2 for better organization! 🎯
