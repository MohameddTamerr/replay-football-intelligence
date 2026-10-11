# RE:PLAY Stage 10 — Player Decision Analysis & Off-Ball Positioning Preparation

## 1. Executive Summary & Core Principle

Stage 10 implements **Player Decision Analysis** and off-ball positioning preparation for the RE:PLAY football intelligence platform.

### Core Principle: Ex-Ante Valuation Separation
A football decision quality evaluation must be strictly **ex-ante**:
- Evaluated based on the information, tactical geometry, spatial pressure, passing lanes, and risk available to the player at the exact moment of decision.
- **A good decision can have a bad outcome** (e.g. well-selected pass intercepted by exceptional defender recovery).
- **A poor decision can have a successful outcome** (e.g. risky low-percentage pass deflected favorably).
- Stage 10 rigorously separates `decision_value` (`option_value_score`) from `realized_outcome`. Realized outcome is recorded purely descriptively and does **not** alter the ex-ante valuation.
- **Strict Boundary**: Stage 10 answers:
  1. *What decision situation did the player face?*
  2. *What options were available?*
  3. *What was the actual choice?*
  4. *What was the ex-ante tactical value of each option?*
  
  Stage 10 does **NOT** judge or label mistakes. Labels such as `MISTAKE`, `BAD_DECISION`, `GOOD_DECISION`, `BEST_DECISION`, `WRONG_POSITION`, `SHOULD_HAVE_PASSED` are strictly barred and deferred to Stage 11.

---

## 2. Frozen Pipeline Provenance & Authoritative Inputs

Stage 10 strictly consumes approved, frozen outputs from upstream stages without modifying them:
- **Stage 7 (Action Spotting)**:
  - `operational_action_spots.jsonl`
  - `action_reliability.jsonl`
- **Stage 8 (Possession & Kinematics)**:
  - `ball_trajectory.jsonl`
  - `possession_states.jsonl`
  - `possession_segments.json`
- **Stage 9 (Tactical Features & Actor Attribution)**:
  - `tactical_frames.jsonl`
  - `event_tactical_snapshots.jsonl`
  - `action_actor_attributions.jsonl`
  - `player_identity_map.json`
  - `tactical_run.json`
- **Pre-Stage-10 Ball Track Reliability Patch**:
  - `raw_ball_candidates.jsonl`
  - `validated_ball_track.jsonl`
  - `ball_reliability_events.jsonl`
  - `ball_reliability_run.json`

### Stage 7 Team Provenance
Preserved separately:
- `stage7_team_label`: Frozen Stage 7 event team (`TEAM_A`, `TEAM_B`, or `null` if conflicting/ambiguous).
- `stage7_team_mapping_status`: Frozen status (`CONFIRMED`, `CONFLICTING`, `AMBIGUOUS`).
- `local_context_team`: Tactical inference from Stage 8/9. Local tactical inference never overwrites Stage 7 truth.

---

## 3. Ball Reliability Gating & Safety

The Pre-Stage-10 Ball Reliability Patch is authoritative for data trust:
- Stage 10 uses `validated_ball_track.jsonl` to gate ball-dependent decision analysis.
- **Rejected Frames**: Frames where raw detections were rejected as pitch-marking/penalty-spot false positives (e.g. F600, F627, F632, F661, F662, F666, F668, F737) are **never** consumed as tactical truth.
- **Sequence F737–F742**:
  - F737–F740: `TEMPORARILY_LOST` (penalty-spot candidate rejected).
  - F741: First true-ball reacquisition (`OBSERVED_VALIDATED`).
  - F742: Validated continuation (historical Stage 8 filter reset anchor).
- If ball status is `UNRELIABLE` or `TEMPORARILY_LOST` during the decision window without reliable prediction, ball-dependent decision analysis is set to `UNAVAILABLE` or degraded to `LOW`.

---

## 4. Player Decision Eligibility & Scope

Every Stage 7 `ACCEPT` event is audited:
- **`PLAYER_LEVEL`**: Requires:
  1. Stage 7 operational action with `ACCEPT` status,
  2. Actor attribution confirmed and reliable (`actor_track_id` known),
  3. Usable tactical coverage,
  4. Validated ball reliability around the decision window.
- **`TEAM_CONTEXT_ONLY`**: When the action is confirmed at team level but the individual player actor is unresolved (e.g., F126, F170, F680, F706).
- **`UNAVAILABLE`**: When tactical coverage is critically degraded or ball tracking is unavailable.

Current Approved Event Breakdown (7 ACCEPT Events):
- **F022 DRIVE**: `PLAYER_LEVEL` (Actor: T30, TEAM_A, attacking RIGHT)
- **F052 PASS**: `PLAYER_LEVEL` (Actor: T30, TEAM_A, attacking RIGHT)
- **F126 PASS**: `TEAM_CONTEXT_ONLY` (Actor UNRESOLVED)
- **F170 DRIVE**: `TEAM_CONTEXT_ONLY` (Actor UNRESOLVED)
- **F300 PASS**: `PLAYER_LEVEL` (Actor: T88, TEAM_B, attacking LEFT)
- **F680 PASS**: `TEAM_CONTEXT_ONLY` (Actor UNRESOLVED)
- **F706 PASS**: `TEAM_CONTEXT_ONLY` (Actor UNRESOLVED)

---

## 5. Event-Local Track ID & Persistent Identity Safety

- **Event-local track IDs** (e.g. T30, T88) are authoritative for event attribution.
- Event-local track T88 is **never** confused with persistent player label `PLAYER_88`.
- Persistent player IDs from `player_identity_map.json` are optional metadata. Merges marked `PROBABLE` are not treated as confirmed. Confidence statuses are always attached.

---

## 6. Decision Timing Estimation

Decision timing is distinct from the physical event execution and Stage 7 spot peak:
- **`decision_frame`**: The tactical commit frame representing the player's final cognitive/tactical window before physical execution.
  - Investigated in a `-0.50s` to `+0.20s` (-12 to +5 frames) window around the event peak.
  - Determined by stable controller possession, ball-player proximity, and initial separation velocity.
- **`execution_frame`**: The physical release or ball separation frame (transition to in-flight/loose ball).
- **`event_peak_frame`**: The Stage 7 model peak spot frame.
- **Timing Statuses**: `CONFIRMED`, `PROBABLE`, `APPROXIMATE`, `UNRESOLVED`.

---

## 7. Actual Action Resolution & Pass Target Inference

`ActualActionResolution` captures what the player actually executed:
- **Pass Targets**: Stage 9 intentionally did not resolve pass receivers. Stage 10 infers actual pass receivers using temporal ball trajectories, candidate receiver geometry, and subsequent ball control over a post-release horizon.
  - Never relies purely on "nearest teammate at event frame".
  - Allowed statuses: `CONFIRMED`, `PROBABLE`, `UNRESOLVED`.
- **Drive Direction**: Evaluated over a short post-decision horizon tracking controller displacement vector, distance carried, and movement angle.

---

## 8. Candidate Option Generation & Census Completeness

At the decision frame, candidate tactical options are systematically generated:

### Option Families
1. **`PASS`**: Teammate receiving options.
2. **`CARRY`**: 8 directional sectors (0°, 45°, 90°, 135°, 180°, 225°, 270°, 315° relative to pitch axes).
3. **`HOLD`**: Ball retention/shielding in current location.
4. **`SHOT`**: Plausible attempt on goal (gated to ≤35m goal distance with known attack direction).

### Pass Receiver Census Completeness
For every decision opportunity, an exhaustive **Receiver Census** is recorded for every visible same-team tactical entity:
- `track_id`
- `same_team`
- `physical_entity_valid`
- `pitch_position_valid`
- `tactical_eligible`: `True` / `False`
- `rejection_reason`: Explicit reason if ineligible (e.g., `ACTOR_HIMSELF`, `OFF_PITCH`, `DUPLICATE_ENTITY`).
- `lane_generated`: Whether a geometric pass lane was computed.
- `visualized`: Visual display flag.
- **Guaranteed Completeness**: Every eligible teammate is included in canonical `candidate_options`, ensuring no invisible omissions occur even if visualization chooses not to draw every lane line.

---

## 9. Decomposed Ex-Ante Option Valuation

Each candidate option is assigned an `option_value_score` computed from decomposed, interpretable utility components:

```
option_value_score = (
    weight_progression * progression_value
  + weight_goal_access * goal_access_value
  + weight_space_gain * space_gain_value
  + weight_pressure_relief * pressure_relief_value
  + weight_lane_safety * lane_safety_value
  + weight_receiver_support * receiver_support_value
  + weight_turnover_risk * turnover_risk_penalty
  + weight_boundary * boundary_penalty
  + weight_coverage * coverage_penalty
  + weight_uncertainty * uncertainty_penalty
)
```

### Key Properties:
1. **Configurable & Transparent**: Weights are strictly defined in `DecisionConfig` and not tuned post-hoc to match outcomes.
2. **Not a Calibrated Probability**: `option_value_score` is a tactical utility score, bounded and normalized for relative comparison.
3. **Independence from Outcome**: The score is strictly computed at the decision frame.
4. **Descriptive Value Gap**:
   ```
   value_gap = highest_available_option_value - actual_option_value
   ```
   This is a descriptive differential, **not** a mistake label or loss metric.

---

## 10. Off-Ball Positioning Preparation

Stage 10 prepares off-ball player analysis for subsequent Stage 11 positioning audit:
- **Sampling Rate**: Sampled at 5 Hz (every 5th frame = 0.20s intervals) plus event-centric frames.
- **Candidate Movements**: For each player, evaluates:
  - `STAY` (0m displacement)
  - 8 cardinal/diagonal directions at 2m and 4m displacements.
  - All movement targets are strictly boundary-clipped to pitch dimensions ([-52.5, 52.5] x [-34.0, 34.0]).
- **Context Evaluation**:
  - Attacking context: passing-lane availability, support distance, space occupation, progressive receiving value.
  - Defending context: distance to nearest opponent, cover distance, team compactness contribution, pressure access.
- **Role Uncertainty**: Where football tactical roles (fullback, winger, striker) are not ground-truth verified, `role_context = UNKNOWN`. No speculative marking assignments are made.

---

## 11. Canonical Outputs & Artifacts

### Canonical Data Artifacts
- `outputs/sample_match/decisions/decision_opportunities.jsonl`
- `outputs/sample_match/decisions/actual_action_resolutions.jsonl`
- `outputs/sample_match/decisions/option_assessments.jsonl`
- `outputs/sample_match/decisions/positioning_opportunities.jsonl`
- `outputs/sample_match/decisions/decision_run.json`

### Visual Validation Artifacts
1. `outputs/validation/stage_10/decision_opportunity_audit.jpg`
2. `outputs/validation/stage_10/pass_option_completeness_audit.jpg`
3. `outputs/validation/stage_10/actual_action_resolution_audit.jpg`
4. `outputs/validation/stage_10/option_value_audit.jpg`
5. `outputs/validation/stage_10/ball_reliability_decision_gate_audit.jpg`
6. `outputs/validation/stage_10/positioning_opportunity_audit.jpg`
7. `outputs/validation/stage_10/decision_context_overlay.mp4` (750 frames, 25 FPS)
8. `outputs/validation/stage_10/topdown_decision_context.mp4` (750 frames, 25 FPS)

### Manual Validation Templates
- `outputs/validation/stage_10/manual_decision_validation_template.json`
- `outputs/validation/stage_10/manual_positioning_validation_template.json`
- `outputs/validation/stage_10/validation.json` (`status = USER_VALIDATION_PENDING`)

---

## 12. Explicit Boundary with Stage 11

| Dimension | Stage 10 (Current) | Stage 11 (Future / NOT STARTED) |
| :--- | :--- | :--- |
| **Cognitive Horizon** | Ex-ante options & landscape at decision commit | Retrospective mistake detection & classification |
| **Valuation Metric** | `option_value_score`, `value_gap` (descriptive) | Decision loss thresholding & blunder identification |
| **Option Assessment** | Highest estimated utility ranking (`#1`, `#2`, ...) | "Mistake" / "Correct decision" categorization |
| **Positioning** | Off-ball opportunity & candidate movements | Positioning error classification (e.g. out of position) |
| **Status** | `USER_VALIDATION_PENDING` | `NOT STARTED` |
