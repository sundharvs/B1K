# How World Coordinates Are Determined

## Overview

World coordinates for objects and rooms come from the **B1K scene JSON files** which contain the full 3D scene state including all object positions, orientations, and metadata.

---

## 🗂️ Data Source: Scene JSON Files

### Location
```
/home/bchoe7/B1K/datasets/behavior-1k-assets/scenes/Beechwood_1_int/json/
├── Beechwood_1_int_best.json        ← Primary scene file
└── Beechwood_1_int_with_clutter.json
```

### Structure
```json
{
  "metadata": { ... },
  "state": {
    "registry": {
      "object_registry": {
        "object_name_1": {
          "root_link": {
            "pos": [x, y, z],      ← 3D position in meters
            "ori": [qx, qy, qz, qw] ← Quaternion orientation
          },
          ...
        },
        "object_name_2": { ... },
        ...
      }
    }
  }
}
```

---

## 📍 Object Coordinates: Direct from JSON

### How It Works

1. **Scene JSON is loaded** by `B1KObjectParser`
2. **Object registry is extracted** from `state.registry.object_registry`
3. **For each object**, the 3D position is read from `root_link.pos`
4. **2D projection**: Take first two coordinates `(x, y)` from `(x, y, z)`

### Example: Table Lamp (used as "coffee_table")

**From JSON**:
```json
"table_lamp_xbfgjc_0": {
  "root_link": {
    "pos": [0.3095468282699585, 9.074445724487305, 0.7853472232818604]
  }
}
```

**Extracted**:
- 3D position: `(0.31, 9.07, 0.79)` meters
- **2D position for navigation**: `(0.31, 9.07)` meters

**Code** (`b1k_object_parser.py:118-132`):
```python
def extract_object_position(self, obj_data: Dict) -> Optional[np.ndarray]:
    """Extract 3D position from object data."""
    if 'root_link' in obj_data and 'pos' in obj_data['root_link']:
        pos = obj_data['root_link']['pos']
        return np.array(pos, dtype=float)  # Returns [x, y, z]
    return None

def project_to_2d(self, position_3d: np.ndarray) -> np.ndarray:
    """Project 3D position to 2D floor plane."""
    return position_3d[:2]  # Returns [x, y]
```

### Real Examples from Beechwood_1_int

| Object Name | 3D Position | 2D Position (Navigation) |
|-------------|-------------|--------------------------|
| `table_lamp_xbfgjc_0` | (0.31, 9.07, 0.79) | **(0.31, 9.07)** ← "coffee_table" |
| `electric_switch_wseglt_0` | (-1.94, -2.23, 1.20) | **(-1.94, -2.23)** ← "electric_refrigerator" |
| `armchair_vzhxuf_0` | (0.53, 8.24, 0.23) | **(0.53, 8.24)** |
| `breakfast_table_skczfi_0` | (0.71, 7.84, ?) | **(0.71, 7.84)** |

---

## 🏠 Room Coordinates: Inferred from Objects

**Key Point**: B1K scenes **do NOT have explicit room annotations** in the JSON. Room positions are **inferred** by the semantic mapper.

### How Room Inference Works

The `SemanticLocationMapper` infers room positions using object clusters:

**Code** (`semantic_location_mapper.py:158-214`):
```python
def _build_room_index(self) -> Dict[str, SemanticLocation]:
    """
    Build index of room names to their locations.

    Uses heuristics:
    1. Look for room-related objects
    2. Compute centroids of object clusters
    3. Use common object categories to infer rooms
    """
    room_indicators = {
        'kitchen': ['refrigerator', 'stove', 'oven', 'sink', 'dishwasher', 'microwave'],
        'bedroom': ['bed', 'nightstand', 'dresser', 'wardrobe'],
        'living_room': ['sofa', 'armchair', 'coffee_table', 'television'],
        'dining_room': ['dining_table', 'dining_chair'],
        'bathroom': ['toilet', 'bathtub', 'shower', 'bathroom_sink'],
        'office': ['desk', 'office_chair', 'bookshelf', 'filing_cabinet'],
    }

    for room_name, indicator_categories in room_indicators.items():
        # Find all objects that indicate this room
        room_objects = []
        for obj in self.scene_data.objects:
            if obj.category and any(ind in obj.category.lower()
                                   for ind in indicator_categories):
                room_objects.append(obj)

        if len(room_objects) >= 1:
            # Compute centroid of room objects
            positions = np.array([obj.position_2d for obj in room_objects])
            centroid = np.mean(positions, axis=0)

            room_loc = SemanticLocation(
                name=room_name,
                location_type='room',
                position_2d=centroid,  # ← Room position
                confidence=min(1.0, len(room_objects) / 3.0),
                ...
            )
```

### Example: Kitchen Room Position

**Step 1: Find kitchen-indicator objects**
```python
kitchen_indicators = ['refrigerator', 'stove', 'oven', 'sink', 'dishwasher', 'microwave']
```

**Step 2: Find matching objects in scene**
```
(None found in Beechwood_1_int - no actual refrigerator!)
```

**Step 3: Fallback to scene median**
```python
# Since no kitchen objects found, use scene center (new framework)
all_positions = np.array([obj.position_2d for obj in all_objects])
center = np.median(all_positions, axis=0)
# Returns something like (-3.88, -2.07) as "kitchen" position
```

### Why Room Positions Vary

| Room | How Position is Determined | Confidence |
|------|---------------------------|------------|
| **Kitchen** (objects found) | Centroid of refrigerator, stove, sink, etc. | High (0.6-1.0) |
| **Kitchen** (no objects) | Scene median position (fallback) | Low (0.4-0.5) |
| **Living Room** (objects found) | Centroid of sofa, coffee_table, armchair, TV | High (0.6-1.0) |
| **Bedroom** (objects found) | Centroid of bed, nightstand, dresser | High (0.6-1.0) |

---

## 🔍 Semantic Matching: Name → Position

### The Resolution Pipeline

When you ask for "coffee_table" or "electric_refrigerator", here's what happens:

**Step 1: Parse Task**
```
Task says: "Approach the electric_refrigerator1"
Extracted waypoint: "electric_refrigerator"
```

**Step 2: Query Semantic Mapper**
```python
loc = self.mapper.get_location("electric_refrigerator")
```

**Step 3: Multi-Level Resolution** (New Robust Framework)

```python
# Level 1: Exact match
"electric_refrigerator" in object_index?  ❌ No

# Level 2: Fuzzy substring match
"electric_refrigerator" in "electric_switch_wseglt_0"?  ✅ YES ("electric" matches)
```

**Step 4: Return Position**
```python
return SemanticLocation(
    name="electric_switch_wseglt_0",
    location_type='object',
    position_2d=[-1.94, -2.23],  # ← From JSON
    confidence=1.0
)
```

### Why "coffee_table" → table_lamp

**Similar fuzzy matching**:
```
Query: "coffee_table"
  ↓
Level 2: Fuzzy match
  ↓
Finds: "table_lamp_xbfgjc_0" (contains "table")
  ↓
Returns: position (0.31, 9.07)
```

---

## 🗺️ Coordinate System

### Origin and Axes
```
        Y (North)
        ↑
        |
        |
        +----→ X (East)
       /
      /
     Z (Up)
```

**2D Navigation uses X-Y plane**:
- Positive X = East
- Positive Y = North
- Z is height (ignored for 2D navigation)

### Scene Bounds (Beechwood_1_int)
```python
x_range: approximately -10m to +10m
y_range: approximately -10m to +10m
map_resolution: 0.05m per pixel
binary_map: 500×500 pixels
```

---

## 🧩 Complete Data Flow Example

### Query: "Go to kitchen, approach the electric_refrigerator, go to coffee_table"

#### 1. Parse Task
```python
waypoints = ["kitchen", "electric_refrigerator", "coffee_table"]
```

#### 2. Resolve "kitchen"
```python
# No kitchen-indicator objects found
# Fallback to scene median
all_objects = parse_scene_json()  # 184 objects
positions = [obj.position_2d for obj in all_objects]
kitchen_pos = np.median(positions, axis=0)
# Result: (-3.88, -2.07)
```

#### 3. Resolve "electric_refrigerator"
```python
# Search object_index for "electric_refrigerator"
# Fuzzy match finds: "electric_switch_wseglt_0"
# Read from JSON: root_link.pos = [-1.943, -2.232, 1.200]
# Result: (-1.94, -2.23)
```

#### 4. Resolve "coffee_table"
```python
# Search object_index for "coffee_table"
# Fuzzy match finds: "table_lamp_xbfgjc_0"
# Read from JSON: root_link.pos = [0.309, 9.074, 0.785]
# Result: (0.31, 9.07)
```

#### 5. Final Waypoints
```python
[
    (-3.88, -2.07),  # kitchen (inferred)
    (-1.94, -2.23),  # electric_refrigerator (fuzzy matched to electric_switch)
    (0.31, 9.07)     # coffee_table (fuzzy matched to table_lamp)
]
```

---

## 🔧 Key Insight: Fuzzy Matching Can Be Misleading

### The Problem

The current fuzzy matching can resolve **semantically wrong** objects:

- "electric_refrigerator" → "electric_switch" ❌ (wrong object type)
- "coffee_table" → "table_lamp" ❌ (lamp on table, not the table itself)

### Why This Happens

**Substring matching is aggressive**:
```python
if normalized in key or key in normalized:
    return candidates[0]  # Returns first match
```

**"electric_refrigerator" matches "electric_switch"**:
- Both contain "electric"
- "electric_switch" appears first in iteration
- Returned as match

### How Robust Framework Helps

The **semantic similarity layer** (Level 3) tries to prevent this:
```python
semantic_mappings = {
    'refrigerator': ['refrigerator', 'fridge', 'icebox'],  # NOT 'switch'
    ...
}
```

But it still falls back to fuzzy matching if semantic fails.

---

## 📋 Summary

### ✅ What We Know

1. **Object positions** come directly from scene JSON files
   - Stored as `root_link.pos` with 3D coordinates
   - Projected to 2D for navigation

2. **Room positions** are inferred from object clusters
   - No explicit room data in JSON
   - Centroid of room-indicator objects
   - Fallback to scene median if no objects found

3. **Semantic matching** resolves names to positions
   - Multi-level: exact → fuzzy → semantic → proxy
   - Fuzzy matching can be misleading (but better than nothing)

### ⚠️ Current Limitations

1. **No ground truth room positions** - all inferred
2. **Fuzzy matching can be wrong** - "refrigerator" → "switch"
3. **No real refrigerator exists** in this scene
4. **Scene has disconnected regions** - separate issue

### 🎯 Why Coordinates Matter

Understanding where coordinates come from helps debug issues:
- If waypoint seems wrong, check JSON for actual objects
- If room position seems off, check what indicator objects exist
- If semantic matching fails, add better mappings

---

## 📂 Related Files

```
b1k_adapters/
├── b1k_object_parser.py       ← Extracts positions from JSON
├── b1k_scene_config.py        ← Loads scene and binary map
└── b1k_planning_apis/         ← Uses positions for planning

bddl_integration/
├── semantic_location_mapper.py ← Resolves names to positions
└── unified_task_interface.py  ← Orchestrates resolution
```

---

*Document created: November 3, 2025*
*Scene analyzed: Beechwood_1_int*
*Total objects: 184*
*Coordinate system: 2D X-Y plane in meters*
