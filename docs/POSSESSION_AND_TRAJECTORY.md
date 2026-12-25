# Stage 8 — Ball Possession & Trajectory

## 1. Overview and Objective

Stage 8 performs frame-level **ball trajectory temporal reconstruction** and **multi-signal possession state inference** for the RE:PLAY pipeline.

It answers two fundamental instantaneous questions for every video frame:
1. **Where is the match ball moving on the pitch plane, and what is its velocity/trajectory quality?**
2. **Who most likely controls the ball right now (which player, which team, or is it a loose/in-flight ball)?**

### Explicit Pipeline Boundary
- **Input Artifacts (Strictly Frozen Upstream)**:
  - Stage 6: [game_state.jsonl](file:///c:/Users/user/Downloads/REPLAY/outputs/sample_match/gamestate/game_state.jsonl) (ground-plane pitch coordinates, `tactical_analysis_eligible == True` human filter, observed/predicted ball flags).
  - Stage 7: [operational_action_spots.jsonl](file:///c:/Users/user/Downloads/REPLAY/outputs/sample_match/actions/operational_action_spots.jsonl) and [action_reliability.jsonl](file:///c:/Users/user/Downloads/REPLAY/outputs/sample_match/actions/action_reliability.jsonl). High-trust actions require `operational_status == ACCEPT`.
- **What Stage 8 DOES**:
  - 2D pitch-plane ball trajectory filtering (EMA smoothing with physical reset boundaries).
  - Multi-signal interpretable possession control scoring (distance, relative motion, ball observation quality, persistence).
  - Frame-level classification into canonical states: `PLAYER_CONTROLLED`, `TEAM_CONTROLLED_UNRESOLVED_PLAYER`, `LOOSE_BALL`, `IN_FLIGHT`, `OUT_OF_PLAY`, `UNKNOWN`.
  - Contiguous possession segmentation and transition classification (`TEAM_TURNOVER`, `SAME_TEAM_NEW_PLAYER`, etc.).
  - Explicit uncertainty attribution (`BALL_PREDICTED`, `MULTIPLE_CLOSE_PLAYERS`, `TEAM_CONFLICT`, etc.).
- **What Stage 8 DOES NOT DO (Forbidden Boundary to Stage 9+)**:
  - NO tactical feature extraction (no pitch control surfaces, no passing lane evaluation, no defensive lines).
  - NO pressure models or Expected Threat (xT) calculation.
  - NO player decision evaluation, counterfactual analysis, or tactical mistake detection.
  - Stage 9 and later remain **NOT STARTED**.

---

## 2. Canonical Possession State Definitions

Possession is never forced onto every frame. Ambiguity is preserved explicitly:

| State Type | Description | Attribution Criteria |
| :--- | :--- | :--- |
| `PLAYER_CONTROLLED` | A specific tactical human demonstrates clear, dominant spatial and kinematic control of the ball. | Top candidate control score $\ge 0.58$, lead margin over 2nd candidate $\ge 0.12$, ball observed or short gap. |
| `TEAM_CONTROLLED_UNRESOLVED_PLAYER` | Team possession is unambiguous, but individual player attribution is contested or unresolvable. | Moderate control score ($\ge 0.40$), or multiple close candidates from the *same* team, or long predicted ball streak. Player track ID is set to `null`. |
| `LOOSE_BALL` | The ball is traveling independently across the pitch turf, contested between opposing teams, or separating rapidly. | No tactical candidate within 3.5m has sufficient control score, or opposing candidates have equal high scores (`TEAM_CONFLICT`). |
| `IN_FLIGHT` | The ball is traveling airborne / in high-velocity flight across the pitch without player ground contact. | High speed ($>12\text{ m/s}$) with no nearby players ($>2.5\text{ m}$), or supported by accepted aerial actions (`HIGH_PASS`, `CROSS`, `HEADER`). |
| `OUT_OF_PLAY` | The ball has crossed pitch boundaries or play is stopped. | Projected ball position $|x| > 54.5\text{ m}$ or $|y| > 36.0\text{ m}$, or supported by accepted restart events. |
| `UNKNOWN` | Projection is invalid, calibration is unavailable, or ball detection is lost. | Preserved as null/unknown without fabricated guesses. |

---

## 3. Interpretable Multi-Signal Control Score

Possession is **NOT** a simple "nearest player to ball" heuristic. A defender standing 1.0m from a bullet pass is not in possession.

For each tactical human candidate within `max_candidate_dist_m = 3.5m`:

### 3.1. Distance Gating & Categorical Zones
- $\le 1.0\text{ m}$: `VERY_CLOSE` (exponential score bonus)
- $1.0\text{--}2.0\text{ m}$: `CLOSE`
- $2.0\text{--}3.0\text{ m}$: `NEAR`
- $> 3.0\text{ m}$: `FAR`

### 3.2. Relative Motion & Coherence
- Compares player displacement vector with ball displacement vector over $\Delta t = 40\text{ ms}$:
  $$\vec{v}_{rel} = \vec{v}_{ball} - \vec{v}_{player}$$
- If distance is increasing and $|\vec{v}_{rel}| > 8.0\text{ m/s}$ (`SEPARATING`): heavily penalizes control score.
- If moving together (`COHERENT`, $|\vec{v}_{rel}| \le 3.0\text{ m/s}$): grants coherence bonus.
- If ball is stationary/slow ($< 1.5\text{ m/s}$): distance dominates.

### 3.3. Ball Observation Quality Factor
- Directly observed ball: factor $= 1.0$.
- Predicted tracking ball: factor degrades gracefully with streak length:
  $$\text{factor} = \max(0.40, 0.75 - 0.10 \times \text{predicted\_streak})$$
- When ball is predicted at peak, player-level control degrades to `TEAM_CONTROLLED_UNRESOLVED_PLAYER` or `LOOSE_BALL` with `BALL_PREDICTED` uncertainty.

### 3.4. Temporal Persistence & Hysteresis
- Candidates who held control on preceding frames receive a persistence bonus ($+0.10$).
- Sliding temporal hysteresis bridges isolated 1-frame tracking dropouts while immediately allowing genuine turnovers with large score margins ($>0.65$).

---

## 4. Ball Trajectory Reconstruction & Filtering

### Ground-Plane Projection Limitation
- **CRITICAL**: Reconstructed $(x, y)$ coordinates represent the planar pitch projection assuming ground contact ($z = 0$).
- Elevated/airborne trajectory cannot yield true 3D parabolic height from a single broadcast view. True ball height is **NEVER** claimed.

### Robust Temporal Filtering
- Raw Stage 6 coordinates (`x_raw`, `y_raw`) remain strictly preserved.
- Smoothed coordinates (`x_filtered`, `y_filtered`) use Exponential Moving Average (EMA, $\alpha = 0.45$).
- **Filter Reset Boundaries**: The smoothing filter resets (clearing velocity and setting `FILTER_RESET`) on:
  1. Long observation gaps ($> 10$ frames).
  2. Camera calibration discontinuity or `calibration_status != VALID`.
  3. Physically implausible spatial jumps ($> 8.0\text{ m}$ between frames).
- Velocity and acceleration are calculated only across valid continuous intervals. Implausible velocity spikes ($> 45\text{ m/s}$) are flagged descriptively without silent deletion.

---

## 5. Transition Semantics & Turnovers

Transitions between consecutive frames and segments are explicitly classified:
- `TEAM_TURNOVER`: Possession flips from `TEAM_A` to `TEAM_B` (or vice-versa), whether directly or across a loose/flight phase.
- `SAME_TEAM_NEW_PLAYER`: Ball control passes between teammates without an opposing turnover.
- `SAME_PLAYER_CONTINUES`: Sustained individual drive or dribble.
- `CONTROL_TO_LOOSE` / `LOOSE_TO_CONTROL`: Play transitions between controlled and contested states.
- `CONTROL_TO_IN_FLIGHT` / `IN_FLIGHT_TO_CONTROL`: Aerial passes and clearances.
- `OUT_OF_PLAY` / `UNKNOWN_TRANSITION`: Dead-ball and boundary events.

---

## 6. Stage 7 Action Support Policy

- High-trust action support is restricted to Stage 7 `operational_status == ACCEPT`.
- An accepted `DRIVE` reinforces sustained player/team control.
- An accepted `PASS` aligns with release and subsequent flight/loose transition.
- Stage 7 `operational_status == REVIEW` actions (e.g. F448 DRIVE with rapid ball separation, F730 DRIVE with peak-predicted ball) provide weak diagnostic signals only and **MUST NEVER** force a possession transition.

---

## 7. Canonical Output Artifacts

| File Path | Description |
| :--- | :--- |
| `outputs/sample_match/possession/ball_trajectory.jsonl` | Frame-by-frame raw, filtered, speed, quality, and calibration mode (750 frames). |
| `outputs/sample_match/possession/possession_states.jsonl` | Frame-by-frame canonical possession state, team, player, evidence, and uncertainty (750 frames). |
| `outputs/sample_match/possession/possession_segments.json` | Contiguous temporal possession intervals with transitions, confidence, and action links. |
| `outputs/sample_match/possession/possession_run.json` | Run metadata, input hashes, descriptive metrics, and sensitivity analysis. |

---

## 8. Validation Artifacts

Generated in `outputs/validation/stage_08/`:
1. `possession_timeline.jpg`: 0–30s horizontal multi-track possession timeline.
2. `possession_overlay.mp4`: 30s broadcast video overlay with HUD, ball marker, and carrier box.
3. `topdown_possession.mp4`: 30s 2D metric pitch animation with tactical humans, ball, and carrier aura.
4. `possession_control_score_audit.jpg`: Multi-panel audit of representative frames and score decompositions.
5. `possession_transition_audit.jpg`: 3-frame contact sheets for all turnovers and key transitions.
6. `ball_trajectory_audit.jpg`: 2D pitch trajectory plot, speed profile, and calibration transition checks.
7. `possession_action_alignment_audit.jpg`: Alignment verification table for all Stage 7 ACCEPT events.
8. `manual_possession_validation_template.json`: Unfilled template for human visual audit.
9. `validation.json`: Validation manifest with initial `USER_VALIDATION_PENDING` status.
