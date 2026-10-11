# Stage 9: Tactical Feature Extraction

## Overview

Stage 9 computes interpretable, pitch-coordinate tactical features describing player spatial context, pressure, candidate passing lanes, team shape, local numerical superiority, space control, and event actor attribution.

**Stage Boundary and Guardrail:**
Stage 9 extracts **features only**. It does **NOT** perform decision quality evaluation, mistake detection, counterfactual action generation, or training scenario generation. All evaluation and decision analysis are strictly reserved for Stage 10 and subsequent stages.

---

## 1. Frozen Input Dependencies

Stage 9 is downstream of Stage 8 and consumes frozen outputs from previous approved pipeline stages:

- **Stage 6 (`outputs/sample_match/gamestate/game_state.jsonl`)**:
  - Filtered by `tactical_analysis_eligible == True` (human players on pitch with valid homography projection).
  - Tracker activity (`tracker_active`) is never treated as tactical ground truth.
- **Stage 7 (`outputs/sample_match/actions/operational_action_spots.jsonl`, `action_reliability.jsonl`)**:
  - Operational status (`ACCEPT`, `REVIEW`).
  - Action class, confidence tier, and team mapping uncertainty.
- **Stage 8 (`outputs/sample_match/possession/`)**:
  - `ball_trajectory.jsonl` (2D pitch coordinates, velocity, trajectory quality).
  - `possession_states.jsonl` (`PLAYER_CONTROLLED`, `TEAM_CONTROLLED_UNRESOLVED_PLAYER`, `LOOSE_BALL`, `IN_FLIGHT`, `UNKNOWN`, `OUT_OF_PLAY`).
  - `possession_segments.json` & `possession_run.json`.

---

## 2. Feature Definitions & Methodologies

### 2.1 Player Spatial Context
For every tactical player at every usable frame:
- Absolute pitch coordinates: $(x, y)$ in meters from pitch center $[-52.5, +52.5] \times [-34.0, +34.0]$.
- Movement velocity & speed $(\dot{x}, \dot{y}, v)$, with movement direction angle $\theta \in [-\pi, \pi]$ as an orientation proxy (explicitly flagged as `proxy` when true body orientation is unobserved).
- Distance to ball: $d_{\text{ball}} = \|\mathbf{p} - \mathbf{b}\|_2$.
- Distances to nearest teammate and nearest opponent.
- Proximity counts: opponents within 2m, 3m, 5m; teammates within 3m, 5m, 10m.
- Local team numerical balance: $N_{\text{teammates}}(r) - N_{\text{opponents}}(r)$.
- Boundary distances: touchlines ($y = \pm 34.0\text{m}$) and goal lines ($x = \pm 52.5\text{m}$).
- Goal distance and goal angle subtended by goal posts.

### 2.2 Pressure Model
Pressure is modeled as an interpretable, decomposed geometric state rather than a single black-box probability or one nearest-opponent distance:
1. **Distance Decay**: Cumulative proximity pressure $\sum_i \exp(-d_i / \sigma)$ over all nearby opponents.
2. **Opponent Closing Velocity**: Opponents moving toward the focal player ($-\mathbf{v}_i \cdot \hat{\mathbf{r}}_i > 0$) add dynamic closing pressure.
3. **Escape Angular Span**: Largest unobstructed angular opening in $[0, 2\pi]$ radians around the player. Narrow openings amplify pressure.
4. **Touchline Restriction**: Proximity to pitch boundaries restricts escape vectors.
5. **Quality Gating**: Decomposed into `HIGH`, `MEDIUM`, `LOW`, `UNAVAILABLE` based on player velocity validity, calibration quality, and visible player density.

### 2.3 Passing-Lane Geometry
For players with ball possession, candidate passing lanes are evaluated to all visible teammates:
- **Geometry**: Pitch-space line segment connecting source $\mathbf{p}_s$ to receiver $\mathbf{p}_r$.
- **Corridor Clearance**: Configurable corridor widths ($0.75\text{m}, 1.0\text{m}, 1.5\text{m}$) are audited. Opponent perpendicular distance to segment $d_{\perp} = \min_{t \in [0, 1]} \|\mathbf{o} - (\mathbf{p}_s + t(\mathbf{p}_r - \mathbf{p}_s))\|$ defines blockage.
- **Progression Metrics**: Forward progress (relative to attacking direction), goal progress ($\Delta d_{\text{goal}}$), pass distance, lateral displacement.
- **Receiver State**: Receiver pressure score and receiver local space area.
- **Non-Judgmental Output**: Lanes are described geometrically. No lane is labeled as "best" or "should have passed".

### 2.4 Team Shape Features
For each team with $\ge 2$ visible tactical players:
- **Centroid**: $(\bar{x}, \bar{y})$ pitch-plane center of mass.
- **Dimensions**: Team width ($\max y - \min y$) and depth ($\max x - \min x$).
- **Convex Hull Area**: Pitch-plane polygon area enclosing visible outfield players.
- **Compactness**: Mean pairwise teammate distance and hull area per visible player.
- **Defensive Line**: Estimated as the deepest outfield player coordinate along the defensive axis.
- **Coverage Quality**: Labeled `HIGH` ($\ge 9$ players), `MEDIUM` (6–8 players), or `LOW` ($< 6$ players), acknowledging broadcast camera limitations.

### 2.5 Space Control (Pitch Partition)
- **Bounded Voronoi Approximation**: Space is partitioned using pitch-bounded Voronoi cells clipped strictly to the field boundary $[-52.5, 52.5] \times [-34.0, 34.0]\text{m}$ using the Sutherland-Hodgman polygon clipping algorithm.
- Robust handling of duplicate/collinear coordinates and boundary artifacts.
- Local cell area (in $\text{m}^2$) and forward-half space are reported per visible player with clear labeling as a geometric baseline.

### 2.6 Attacking Direction Inference
Attacking direction is inferred conservatively from match-wide team centroid positions and action progression:
- Evaluated as `POSITIVE_X`, `NEGATIVE_X`, or `UNKNOWN`.
- If direction is unresolved, progressive features remain `null` to avoid fabrication.
- Sample match result: `TEAM_A` attacks `POSITIVE_X`, `TEAM_B` attacks `NEGATIVE_X`.

---

## 3. Action Actor Attribution

For each Stage 7 operational action spot (`ACCEPT` and `REVIEW`), Stage 9 identifies the executing player:
- **Attribution Statuses**:
  - `CONFIRMED`: High-confidence attribution backed by pre-action Stage 8 player control and proximity.
  - `PROBABLE`: Geometrically closest player of correct team within control radius, but with short temporal gaps.
  - `TEAM_ONLY`: Team is known, but player-level possession is unresolved (e.g. F679/F680 team-unresolved state).
  - `UNRESOLVED`: Conflicting candidates, ambiguous ball state, or track gaps.
- **Safety Policy**: False attribution is far more damaging than unresolved attribution. When Stage 8 indicates `TEAM_CONTROLLED_UNRESOLVED_PLAYER`, Stage 9 strictly outputs `TEAM_ONLY` or `UNRESOLVED` without guessing.

---

## 4. Persistent Player Identity Bridge

- Integrates Stage 4 tracking, Stage 5 jersey recognition, and team affiliations.
- **Conservative Merging**: Multi-track merging requires identical team labels, non-overlapping frame lifetimes, tight spatial proximity at handover ($< 1.0\text{m}$ within $\le 2$ frames), and consistent appearance/jersey evidence.
- Duplicate persistent IDs are preferred over incorrect track mergers.

---

## 5. Event Tactical Snapshots

For every Stage 7 operational event, a multi-timestamp tactical snapshot is extracted at:
- $t - 1.0\text{s}$ (pre-action setup)
- $t - 0.5\text{s}$ (decision phase)
- $t_{\text{event}}$ (execution point)
- $t + 0.5\text{s}$ (immediate outcome)

Each snapshot captures possession state, actor attribution, pressure, candidate passing lanes, team shapes, and space features.

---

## 6. Output Artifacts

### Canonical Outputs (`outputs/sample_match/tactics/`)
1. `tactical_frames.jsonl`: Frame-by-frame canonical tactical state for all 750 frames.
2. `event_tactical_snapshots.jsonl`: 4-phase tactical context snapshots for all 13 Stage 7 events.
3. `action_actor_attributions.jsonl`: Actor attribution records for all 13 Stage 7 events.
4. `player_identity_map.json`: Persistent player identity registry and track mappings.
5. `tactical_run.json`: Execution run metadata, configuration, and input provenance hashes.

### Validation Artifacts (`outputs/validation/stage_09/`)
1. `pressure_audit.jpg`: Multi-panel audit demonstrating decomposed pressure across 5 scenarios.
2. `passing_lane_audit.jpg`: Candidate lane geometry, corridors, and blocker identification.
3. `team_shape_audit.jpg`: Team centroids, convex hulls, and coverage quality.
4. `space_control_audit.jpg`: Pitch-bounded Voronoi space partitioning.
5. `action_actor_attribution_audit.jpg`: Comprehensive audit of all 13 operational action spots.
6. `player_identity_audit.jpg`: Multi-track persistent identity merge verification.
7. `event_tactical_snapshot_audit.jpg`: Multi-phase timeline snapshots for representative events.
8. `tactical_overlay.mp4`: Broadcast-view tactical overlay (750 frames, 25 FPS).
9. `topdown_tactical.mp4`: 2D top-down pitch tactical animation (750 frames, 25 FPS).
10. `manual_actor_validation_template.json`: Review template for human actor validation (null truth fields).
11. `manual_tactical_validation_template.json`: Review template for human tactical feature validation.
12. `validation.json`: Full Stage 9 manifest (`status: USER_VALIDATION_PENDING`, `user_approved: false`).
