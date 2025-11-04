# Interactive Map Annotation Tool - Project Summary

## 🎯 What I Built For You

Two interactive annotation tools to map your custom floor plan for 12 navigation tasks:

### **Tool V1**: Flat Structure Annotator
- Simple flat list of locations/objects
- Pre-defined items only
- Output: `map_annotations.json`

### **Tool V2**: Hierarchical Annotator ⭐ RECOMMENDED
- Objects organized by parent room
- Dynamic item creation (add new items on-the-fly)
- Better for navigation planning
- Output: `map_annotations_hierarchical.json`

---

## 📁 Files Created

### Interactive Tools
- `interactive_annotator.py` (12K) - V1 flat structure
- `interactive_annotator_v2.py` (22K) - V2 hierarchical structure ⭐

### Documentation
- `USAGE_GUIDE.md` - Quick start guide
- `README_ANNOTATOR_V2.md` - V2 detailed documentation
- `README_ANNOTATOR.md` - V1 documentation
- `OUTPUT_FORMAT_COMPARISON.md` - Format differences explained

### Input Files (Your Data)
- `dan_nov3_test_floor.png` - Your custom floor plan
- `tasks_nl.md` - Your 12 navigation tasks

---

## 🚀 Quick Start (V2 Recommended)

```bash
cd /home/bchoe7/B1K/dan_all_claude_generated_scripts/navigation_tasks/bddl_integration/nov3/
python3 interactive_annotator_v2.py
```

### Basic Usage
1. **Window opens** showing floor plan
2. **Left-click** to place current item
3. **Auto-advances** to next item
4. **Press 's'** to save progress

### Advanced Features
- **Press 'r'** → Select room for new items
- **Press 'a'** → Add new item (type name in console)
- **Right-click** → Remove annotation
- **Press 'u'** → Skip to next unannotated item

---

## 📊 V2 Output Structure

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
      "position": {"x": 1200.0, "y": 800.0},
      "type": "room",
      "objects": {
        "coffee_table": {...},
        "fireplace": {...}
      }
    }
  }
}
```

---

## 🎨 Visual Features

### Color Coding
- **Cyan circles** (large) = Rooms
- **Yellow dots** = Furniture
- **Orange dots** = Containers  
- **Lime dots** = Objects
- **Red dashed circle** = Current item (if annotated)

### On-Screen Display
- Current item name and type
- Progress counter (X/48 items)
- Parent room context
- Control instructions

---

## 📝 Pre-Defined Items (48 total)

### 9 Rooms
kitchen, living_room, bedroom, garage, garden, laundry_room, corridor, driveway, outside

### 39 Objects/Furniture
Organized by room:
- **Kitchen**: refrigerator, cabinet, bottles, glasses, cookware, switches
- **Living room**: coffee_table, fireplace, chairs, firewood
- **Bedroom**: bed, blanket, moving_box, switch
- **Garage**: car, groceries (sack, tomato, milk)
- **Garden**: lawn, recycling_bin, plywood
- **Laundry**: hamper, washing_machine
- **Corridor**: papers, switch
- **Driveway**: newspaper
- **Outside**: mailbox, mail

---

## ➕ Dynamic Item Creation

### Example: Adding a "plate" to kitchen

```
1. Press 'r' key
   Console shows: 
   1. kitchen
   2. living_room
   ...
   
2. Type '1' + Enter
   → Selected room: kitchen

3. Press 'a' key
   Console shows:
   Item type: 1=Object, 2=Furniture, 3=Container
   
4. Type '1' + Enter
   Enter item name:
   
5. Type 'plate' + Enter
   → Now click on map to place it

6. Click on map
   ✓ Annotated 'plate' in kitchen at (780.5, 1140.0)
```

---

## 🔄 Next Steps

### After Annotation
Once you've annotated all locations:

1. **Load annotations** into your navigation framework
2. **Create scene adapter** for your custom floor plan
3. **Test navigation tasks** with the 12 tasks defined
4. **Visualize paths** on your custom map

### Integration Example
```python
import json

# Load your annotations
with open('map_annotations_hierarchical.json', 'r') as f:
    scene_data = json.load(f)

# Query positions
kitchen_pos = scene_data['rooms']['kitchen']['position']
fridge_pos = scene_data['rooms']['kitchen']['objects']['refrigerator']

# Use in navigation
plan_path(start=kitchen_pos, goal=fridge_pos)
```

---

## 📦 What Makes V2 Better

| Feature | V1 | V2 |
|---------|----|----|
| Organization | Flat | Hierarchical ✅ |
| Add items | ❌ | ✅ Press 'r' + 'a' |
| Parent-child | ❌ | ✅ Room→Objects |
| Navigation planning | Basic | Optimized ✅ |
| Flexibility | Fixed items | Unlimited ✅ |
| Mental model | Abstract | Intuitive ✅ |

---

## 💡 Tips for Best Results

### Annotation Strategy
1. ✅ **Start with rooms** - Place all 9 rooms first
2. ✅ **Then objects** - Go through objects room-by-room
3. ✅ **Use 'u' key** - Jump to unannotated items quickly
4. ✅ **Save often** - Press 's' after each room

### Placement Tips
- **Rooms**: Click in center/main area of room
- **Furniture**: Click on actual furniture location
- **Objects**: Be precise - affects navigation paths
- **Containers**: Place where they're accessible from

### Console Interaction
- Watch **console/terminal** for 'r' and 'a' prompts
- Don't just look at plot window
- Console shows confirmations

---

## 🐛 Common Issues

**Q: Can't see prompts for adding items?**  
A: Check terminal/console window, not just the plot window

**Q: Want to change an object's room?**  
A: Right-click to remove → Press 'r' → Press 'a' → Re-add with new parent

**Q: Accidentally removed something?**  
A: Just click it again to re-annotate

**Q: Want to add a new room type?**  
A: Edit `ROOM_STRUCTURE` in `interactive_annotator_v2.py` line 32

---

## 📞 Summary

You now have:
- ✅ Interactive annotation tool with hierarchical organization
- ✅ Dynamic item creation capability
- ✅ Clean JSON output format
- ✅ Documentation and examples
- ✅ All 48 items pre-defined from your 12 tasks

**Recommended action**: Start annotating with V2!

```bash
python3 interactive_annotator_v2.py
```

Good luck! 🚀
