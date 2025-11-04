# Annotation Output Format Comparison

## Version 1 (Flat Structure)

**File**: `map_annotations.json`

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
  "bottle_1": {
    "x": 750.0,
    "y": 1160.0,
    "category": "Objects"
  },
  "living_room": {
    "x": 1200.5,
    "y": 800.2,
    "category": "Rooms"
  },
  "coffee_table": {
    "x": 1180.3,
    "y": 820.7,
    "category": "Furniture & Fixtures"
  }
}
```

### Characteristics
- ❌ No parent-child relationships
- ❌ Can't easily query "what's in the kitchen?"
- ❌ Hard to understand spatial organization
- ✅ Simple flat structure
- ✅ Easy to look up single item

## Version 2 (Hierarchical Structure)

**File**: `map_annotations_hierarchical.json`

```json
{
  "rooms": {
    "kitchen": {
      "position": {
        "x": 542.3,
        "y": 1137.8
      },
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
        },
        "bottle_2": {
          "x": 755.0,
          "y": 1162.0,
          "type": "object"
        },
        "kitchen_cabinet": {
          "x": 700.0,
          "y": 1100.0,
          "type": "furniture"
        }
      }
    },
    "living_room": {
      "position": {
        "x": 1200.5,
        "y": 800.2
      },
      "type": "room",
      "objects": {
        "coffee_table": {
          "x": 1180.3,
          "y": 820.7,
          "type": "furniture"
        },
        "fireplace": {
          "x": 1220.0,
          "y": 790.0,
          "type": "furniture"
        }
      }
    }
  }
}
```

### Characteristics
- ✅ Clear parent-child relationships
- ✅ Easy to query "what's in the kitchen?"
- ✅ Spatial organization is clear
- ✅ Type information for each object
- ✅ Better for navigation planning
- ✅ Matches real-world mental model

## Use Cases

### V1 Best For
- Quick lookups: "Where is the refrigerator?"
- Simple visualization
- Flat data processing

### V2 Best For
- **Navigation planning**: "Go to kitchen, then to refrigerator"
- **Task understanding**: "Move all items from living_room to garage"
- **Spatial reasoning**: "What objects are near the kitchen?"
- **Scene understanding**: "Which rooms have furniture?"
- **Hierarchy-aware algorithms**: Room-level path planning

## Example Queries

### "Get all objects in the kitchen"

**V1**:
```python
# Complex - need to filter by some external knowledge
objects = {k: v for k, v in data.items()
           if is_in_kitchen(k)}  # Need external function
```

**V2**:
```python
# Simple - direct access
objects = data["rooms"]["kitchen"]["objects"]
# Returns: {refrigerator: {...}, bottle_1: {...}, ...}
```

### "Find room containing object X"

**V1**:
```python
# Need external mapping or search all items
room = find_room_for_object("bottle_1")  # External function needed
```

**V2**:
```python
# Search through hierarchy
for room_name, room_data in data["rooms"].items():
    if "bottle_1" in room_data["objects"]:
        room = room_name
        break
```

### "Get all furniture in the house"

**V1**:
```python
furniture = {k: v for k, v in data.items()
             if v["category"] == "Furniture & Fixtures"}
```

**V2**:
```python
furniture = {}
for room_name, room_data in data["rooms"].items():
    for obj_name, obj_data in room_data["objects"].items():
        if obj_data["type"] == "furniture":
            furniture[obj_name] = obj_data
```

## Recommendation

**Use V2 (Hierarchical)** for:
- 🤖 Navigation task planning
- 🏠 Scene understanding
- 📊 Spatial reasoning
- 🔄 Multi-room tasks
- 🎯 Context-aware planning

**Use V1 (Flat)** for:
- 📍 Simple coordinate lookups
- 🎨 Basic visualization
- 🔍 Single-item queries

For your 12 navigation tasks involving multi-room activities (e.g., "take bottles from kitchen to living room"), **V2 is strongly recommended**.
