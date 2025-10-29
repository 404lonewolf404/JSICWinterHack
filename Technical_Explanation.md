# Technical Explanation: Frontier Selection Strategy

## Overview

This document describes the frontier selection algorithm implemented for autonomous robot exploration in unknown maze environments. The strategy employs a multi-factor scoring system that balances exploration efficiency, goal-directed behavior, and motion stability.

## Core Algorithm

### 1. Goal Reachability Check

Before evaluating frontiers, the algorithm first checks if the final goal is already reachable in the known map:

- Attempts to plan a path to the goal using the current occupancy grid map
- If successful, the robot navigates directly to the goal, bypassing frontier exploration
- This ensures efficient exploitation once the goal is discovered

### 2. Multi-Factor Scoring System

Each frontier candidate is evaluated using a weighted combination of four factors:

#### Factor 1: Goal-Directed Progress (40% weight)
- **Purpose**: Guide exploration toward the final goal by measuring directional alignment
- **Calculation**:
  - Normalizes vectors: robot-to-goal and robot-to-frontier
  - Computes dot product to measure directional similarity
  - Only considers forward progress: `max(0, dot_product)`
- **Rationale**: Maximizes exploration efficiency by maintaining directional progress toward the ultimate objective. This is the most important factor (40%) as it directly guides exploration toward the goal

#### Factor 2: Proximity to Goal (30% weight)
- **Purpose**: Prioritize frontiers that lead closer to the final destination
- **Calculation**:
  - Computes Euclidean distance from frontier to goal
  - If frontier is closer to goal than robot: `1.0 - frontier_to_goal_dist / robot_to_goal_dist`
  - Otherwise: reduced score based on relative distance increase
- **Rationale**: Accelerates convergence when frontiers advance toward the goal region, complementing the directional progress factor

#### Factor 3: Distance Optimization (20% weight)
- **Purpose**: Balance between exploration coverage and path efficiency
- **Calculation**:
  - Uses BFS distance from `detect_frontiers()` as path cost estimate
  - Normalizes across all frontiers: `1.0 - (dist - min_dist) / (max_dist - min_dist)`
- **Rationale**: Prevents selection of excessively distant frontiers while maintaining exploration coverage

#### Factor 4: Heading Alignment (10% weight)
- **Purpose**: Minimize unnecessary rotation and maintain forward progression
- **Calculation**: 
  - Computes the angle from robot to frontier: `atan2(fy - robot_y, fx - robot_x)`
  - Measures angular difference from current heading: `|ang_diff(dir_to_frontier, robot_theta)|`
  - Scores using cosine function: `cos(heading_diff)` for angles < 90°, zero otherwise
  - Only considers forward-facing directions (≥ 0)
- **Rationale**: Prefers frontiers aligned with current orientation, reducing turning maneuvers while allowing flexibility when necessary. This is a secondary factor (10%) that improves motion stability without overriding goal-directed behavior

### 3. Total Score Calculation

```
total_score = 0.4 × progress_score + 0.3 × proximity_score + 0.2 × dist_score + 0.1 × heading_score
```

The frontier with the highest total score is selected as the navigation target.

### 4. Robustness Mechanisms

- **Fallback Strategy**: If score-based selection fails, chooses the nearest frontier by BFS distance
- **Path Validation**: Verifies path feasibility before updating the frontier goal
- **Alternative Frontier Selection**: If primary frontier path planning fails, attempts up to 5 alternative frontiers sorted by distance
- **State Preservation**: Maintains current path if new planning fails, preventing navigation disruption

## Design Rationale

### Weight Distribution

The weights (40%, 30%, 20%, 10%) are chosen to prioritize:
1. **Goal-directed behavior (70% combined)**: Progress toward goal (40%) and proximity (30%) ensure efficient exploration
2. **Path efficiency (30% combined)**: Distance (20%) and heading alignment (10%) optimize motion stability

This distribution prevents the robot from:
- Oscillating between previously visited areas (heading + progress emphasis)
- Wandering aimlessly (goal proximity emphasis)
- Taking unnecessarily long paths (distance emphasis)

### Coordinate System Consistency

The algorithm maintains consistency between:
- Maze grid coordinates (for frontier detection)
- World coordinates (for path planning)
- Visualization coordinates (for display)

All coordinate conversions use `cell_center()` and `pose_to_cell()` to ensure accuracy.

## Performance Characteristics

- **Time Complexity**: O(F) where F is the number of frontiers, as each frontier is evaluated once
- **Space Complexity**: O(F) for storing frontier scores
- **Efficiency**: Typically processes 5-50 frontiers per iteration depending on map complexity

## Testing and Validation

The implementation has been validated on:
- Random maze layouts with varying complexity
- Snake maze layouts with deterministic structure
- Various starting positions and goal locations

The strategy demonstrates:
- Consistent forward progression (no oscillation)
- Efficient goal convergence
- Robust behavior under different map geometries

## Conclusion

This multi-factor approach effectively balances exploration efficiency, goal-directed navigation, and motion stability. The weighted scoring system provides a principled method for frontier selection that adapts to different maze geometries while maintaining predictable and efficient exploration behavior.

