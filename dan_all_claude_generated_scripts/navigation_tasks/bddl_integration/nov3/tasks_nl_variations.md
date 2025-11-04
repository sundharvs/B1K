# Task Variations for Testing All Planning APIs

This file contains variations of navigation tasks designed to test different planning algorithms:
- A* for global navigation
- RRT for local refinement
- RRT* for optimal path quality
- PRM for multi-query scenarios
- MILP TSP for task scheduling
- Potential Fields for reactive navigation

---

## Group 1: Basic Navigation (A* Primary)

#Task 1
Take both bottles out of the fridge in the kitchen and put them on the coffee table in the living room, then make sure the fridge is closed.
**Expected APIs**: astar (fixed order navigation)

#Task 2
Bring the mail from the mailbox outside and put it on the coffee table in the living room, then make sure the mailbox is closed when you're done.
**Expected APIs**: astar (fixed order navigation)

#Task 3
Go to the garage, take the sack with the tomato and the carton of milk out of the car, bring them to the kitchen, put both the tomato and the milk into the refrigerator, and make sure both the car and the refrigerator are closed when you're done.
**Expected APIs**: astar (global) + rrt (local refinement at car and fridge)

---

## Group 2: Hierarchical Navigation (A* + RRT)

#Task 4
Navigate to the bedroom, then carefully approach the nightstand and pick up the book, being careful not to bump into the bed or dresser.
**Expected APIs**: astar (to bedroom) + rrt (local approach to nightstand)

#Task 5
Go to the kitchen area, then navigate precisely to the refrigerator door handle while avoiding the kitchen island and counter.
**Expected APIs**: astar (to kitchen) + rrt (precise approach to fridge handle)

#Task 6
Move from the living room to the garage, then carefully navigate between the parked car and shelving units to reach the toolbox in the far corner.
**Expected APIs**: astar (to garage) + rrt (complex local navigation around obstacles)

---

## Group 3: Flexible Order Collection (MILP TSP + A*)

#Task 7
Pick up all the pieces of paper from different rooms (bedroom, kitchen, living room) and put them into the recycling bin. Visit rooms in the most efficient order.
**Expected APIs**: milp_tsp (order optimization) + astar (paths between rooms)

#Task 8
Collect all dirty clothes from the bedroom hamper, bathroom floor, and laundry room, and put them into the washing machine. Minimize total travel distance.
**Expected APIs**: milp_tsp (optimal collection order) + astar

#Task 9
Turn off all the light switches in every room of the house (bedroom, kitchen, living room, bathroom, garage, garden). 
**Expected APIs**: milp_tsp (optimal room visit order) + astar

---

## Group 4: Multi-Query Navigation (PRM)

#Task 10
Patrol the house by repeatedly visiting 5 checkpoints: front door, back door, garage door, bedroom window, and living room window. Complete 3 patrol loops using the same efficient route.
**Expected APIs**: prm (build roadmap once, query multiple times)

#Task 11
Deliver items from the kitchen to multiple rooms: bring a plate to the bedroom, a glass to the living room, utensils to the garage, and napkins to the bathroom. Use the same navigation roadmap for all deliveries.
**Expected APIs**: prm (multi-query in same environment)

#Task 12
Check all appliances in the house (refrigerator, washing machine, dishwasher, oven, water heater) and verify they are off. Visit each appliance twice - once to check, once to confirm.
**Expected APIs**: prm (multiple queries to same locations)

---

## Group 5: Optimal Path Quality (RRT*)

#Task 13
Navigate through the cluttered garage to reach the toolbox in the far corner. Find the shortest possible path while avoiding boxes, shelves, car, and workbench.
**Expected APIs**: rrt_star (optimal path through complex obstacles)

#Task 14
Move from the front door to the back door through the house interior. Find the shortest path that avoids all furniture, using path optimization for efficiency.
**Expected APIs**: rrt_star (optimal path quality matters)

#Task 15
Navigate through the narrow corridor between the kitchen and living room while avoiding furniture on both sides. Path quality and smoothness are critical.
**Expected APIs**: rrt_star (smooth optimal path in constrained space)

---

## Group 6: Flexible Order with Quality (MILP TSP + RRT*)

#Task 16
Collect all pieces of firewood scattered in the garden, driveway, and garage. Visit locations in optimal order and use high-quality paths through cluttered areas.
**Expected APIs**: milp_tsp (order optimization) + rrt_star (quality paths)

#Task 17
Water all plants in the house (bedroom, living room, kitchen, garden). Find the optimal watering order and navigate with smooth, efficient paths to avoid spilling water.
**Expected APIs**: milp_tsp (optimal order) + rrt_star (smooth paths)

---

## Group 7: Hierarchical with Multi-Query (A* + PRM)

#Task 18
Inspect all windows in the house for proper closure. First navigate to each room using A*, then use a pre-computed roadmap to efficiently check multiple windows within each room.
**Expected APIs**: astar (room-to-room) + prm (multi-query within rooms)

#Task 19
Clean all surfaces in the kitchen: countertop, island, table, and stovetop. Navigate to the kitchen once, then use efficient paths to reach each surface multiple times for cleaning and inspection.
**Expected APIs**: astar (to kitchen) + prm (multiple queries to surfaces)

---

## Group 8: Complex Multi-API Tasks

#Task 20
Organize the garage: collect all tools from the driveway and garden (optimal collection order), navigate through cluttered garage (high-quality path), and place each tool precisely on the shelf (local refinement).
**Expected APIs**: milp_tsp (collection order) + rrt_star (garage navigation) + rrt (shelf approach)

#Task 21
Prepare the house for guests: collect items from optimal order (bedroom, bathroom, kitchen), navigate through house with quality paths, and place items precisely on the dining table.
**Expected APIs**: milp_tsp (collection order) + rrt_star (quality paths) + rrt (precise placement)

#Task 22
Conduct a security check: patrol all entry points (front door, back door, garage door, windows) in optimal order, using a pre-built roadmap for efficiency, with precise approaches to each checkpoint.
**Expected APIs**: milp_tsp (patrol order) + prm (efficient multi-query) + rrt (precise approaches)

---

## Summary by Planning API

### A* (Grid-based Global Navigation)
- Tasks 1, 2, 3: Basic navigation
- Tasks 4-6: Global component of hierarchical tasks
- Tasks 7-9: Global paths in TSP tasks
- Tasks 18-19: Room-to-room navigation

### RRT (Local Sampling-based Refinement)
- Tasks 3-6: Local precise approaches
- Task 20: Precise shelf placement
- Task 22: Precise checkpoint approaches

### RRT* (Optimal Sampling-based)
- Tasks 13-15: Optimal paths through complex spaces
- Tasks 16-17: Quality paths in TSP scenarios
- Tasks 20-21: Quality paths in multi-API tasks

### PRM (Multi-Query Roadmap)
- Tasks 10-12: Multiple queries in same environment
- Tasks 18-19: Multi-query within local areas
- Task 22: Efficient patrol with roadmap

### MILP TSP (Task Scheduling)
- Tasks 7-9: Flexible order collection
- Tasks 16-17: Optimal collection with quality paths
- Tasks 20-22: Complex multi-objective tasks

### Potential Fields (Reactive Navigation)
- Note: Requires obstacle extraction from binary map
- Could be used for smooth reactive approaches
- Not included in main tasks due to environment compatibility

---

## Testing Recommendations

1. **Test Group 1-2 first**: Basic A* and hierarchical A*+RRT
2. **Test Group 3**: TSP optimization with A*
3. **Test Group 4**: PRM multi-query efficiency
4. **Test Group 5**: RRT* path quality
5. **Test Group 6-8**: Complex multi-API orchestration

Expected success rates:
- Groups 1-2: 80-90% (well-tested patterns)
- Group 3: 70-80% (TSP adds complexity)
- Group 4: 60-70% (PRM requires roadmap management)
- Group 5: 70-80% (RRT* is reliable)
- Groups 6-8: 50-60% (complex orchestration)
