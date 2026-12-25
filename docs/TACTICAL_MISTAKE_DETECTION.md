# Stage 11: Tactical Mistake Detection

## 1. Overview & Core Philosophy

Stage 11 establishes a conservative, uncertainty-aware framework for identifying tactical mistakes in professional association football matches. Crucially, a **tactical mistake is not**:
- a failed pass,
- a lost ball or turnover,
- a missed shot,
- a low-ranked option,
- a non-rank-1 option, or
- a large value gap by itself.

Instead, mistake classification requires **sufficient multi-dimensional evidence**:
1. **Credible actual-action resolution** (verified actor identity, confirmed timing, and known actual physical choice).
2. **Credible superior alternatives** (at least one dominant, unblocked, physically feasible alternative).
3. **Sufficient tactical coverage** (broad spatial field-of-view capturing teammates and opponents).
4. **Reliable ball state** (verified ball observations, free of field-marking artifacts or false penalty-spot tracks).
5. **Robust value separation** (the value gap must be substantial and survive weight sensitivity perturbations).

---

## 2. Ex-Ante Principle & Outcome Independence

Tactical decisions are evaluated strictly using information available **before** execution commitment:
- A decision may be tactically sound yet fail due to execution error or opponent brilliance.
- A poor decision may succeed due to defensive blunders or fortunate deflections.
- **Outcome Independence Test**: Realized outcomes (e.g. turnover, retention) are stored separately as descriptive metadata only. Rerunning classification with realized outcome hidden yields identical classifications, confidences, and value gaps.

---

## 3. Two Distinct Mistake Branches

Stage 11 strictly partitions analysis into two independent branches:

### Branch A: On-Ball Decision Mistakes (`DecisionMistakeRecord`)
Evaluates ball controllers at confirmed decision moments (from Stage 10 `decision_opportunities.jsonl`).
- **Eligibility Requirements**:
  - `decision_scope == PLAYER_LEVEL` with confirmed actor track.
  - Actual action resolved (`actual_option_id` known, `actual_assessment_status == CONFIRMED`).
  - Ball reliability `TRUSTED_OBSERVED` or `TRUSTED_PREDICTED`.
  - Tactical coverage `HIGH`.
  - Complete candidate option set.
  - If any critical element is missing $\rightarrow$ `INSUFFICIENT_EVIDENCE`.
- **Pass Receiver Safety Invariant**: For unresolved pass targets (e.g. F052 and F300), Stage 11 **never** fabricates receiver truth or promotes non-authoritative hypotheses (T43, T49) to ground truth. These events remain strictly `INSUFFICIENT_EVIDENCE`.

### Branch B: Off-Ball Positioning Mistakes (`PositioningMistakeRecord` & `PositioningMistakeEpisode`)
Evaluates off-ball players sampled across the pitch (from Stage 10 `positioning_opportunities.jsonl`).
- **Eligibility Requirements**:
  - Valid on-pitch source position ($x \in [-52.5, 52.5]$, $y \in [-34.0, 34.0]$).
  - Positioning quality and coverage $\neq$ `LOW`.
  - `STAY` baseline option available.
- **Temporal Persistence & Clustering**: A single instant of sub-optimal positioning is treated as transient geometric noise. Only continuous temporal clusters spanning multiple 5 Hz samples ($\ge 2$ samples, $\ge 0.4\text{s}$) form `PositioningMistakeEpisode` records.

---

## 4. Classification & Confidence Policies

### Statuses
- **`MISTAKE`**: Strict evidence threshold. High-quality tracking, confirmed actual action, robust value gap ($\ge 0.25$ for on-ball, $\ge 0.20$ peak for positioning), stable dominant alternatives, survives $\pm 20\%$ weight sensitivity.
- **`POSSIBLE_MISTAKE`**: Meaningful gap ($\ge 0.15$ on-ball, $\ge 0.12$ positioning) with moderate evidence or transient duration.
- **`NO_CLEAR_MISTAKE`**: Actual choice is competitive with alternatives (gap below minimum threshold or rank 1).
- **`INSUFFICIENT_EVIDENCE`**: Critical tracking, actor, target, coverage, or ball evidence is unavailable.

### Confidence Levels
- **`HIGH`**: Full physical coverage, trusted ball observations, verified actor/target resolution, stable across sensitivity runs.
- **`MEDIUM`**: Minor tracking or coverage limits; stable gap but moderate context.
- **`LOW`**: Significant tracking uncertainty; non-definitive.
- **`UNAVAILABLE`**: Missing prerequisite inputs.

---

## 5. Decomposed Option Value & Weight Sensitivity

To ensure conclusions do not depend on arbitrary scoring weights, Stage 11 subjects candidate decisions to systematic sensitivity sweeps ($\pm 10\%$ and $\pm 20\%$ variations across 9 decomposed weight profiles):
- Pitch progression weights ($\pm 20\%$)
- Turnover risk penalty weights ($\pm 20\%$)
- Boundary proximity penalty weights ($\pm 20\%$)
- Lane safety and pressure relief weights ($\pm 20\%$)

**F022 Case Study**:
- Actual choice `opt_carry_sector_4` (backward carry toward own touchline) has baseline value $-0.0725$ (rank 17/18).
- Top alternative `opt_pass_t19` has value $+0.3583$ (unblocked forward pass to teammate T19, gap $0.4308$).
- Across all $\pm 20\%$ sensitivity runs:
  - Value gap range: $[0.3853, 0.4721]$ (strictly $\ge 0.25$).
  - Rank range: $[16, 18]$ (consistently bottom quartile).
  - Top alternative identity: $100\%$ stable as `opt_pass_t19`.
  - Classification: $100\%$ stable as `MISTAKE`.

---

## 6. Context Decomposition & Positioning Safety

Off-ball positioning is partitioned into 6 distinct tactical context types:
1. `ATTACKING_SUPPORT`: Supporting the ball controller within 15m.
2. `ATTACKING_SPACE_OCCUPATION`: Occupying space, width, or depth $>15\text{m}$ from the ball.
3. `DEFENSIVE_COVER`: Providing depth behind the pressing line.
4. `DEFENSIVE_COMPACTNESS`: Maintaining team block structure.
5. `PRESSURE_ACCESS`: Pressing or closing down opponents within 8m of the ball.
6. `LANE_OBSTRUCTION`: Occupying passing lanes within 6m of an opponent.

**Safety Invariants**:
- **Role Uncertainty**: Role context is `UNKNOWN`. Stage 11 does not assert role-specific claims (e.g. "center-back stepped out").
- **Marking Safety**: No individual marking fault is claimed without verified assignment data.

---

## 7. Downstream Boundary: Stage 12 Separation

Stage 11 identifies tactical mistakes and reference alternatives descriptively. It **does not**:
- perform counterfactual trajectory simulation,
- simulate future defensive reactions,
- generate 3D replay animations, or
- prescribe coaching or training drills.

Counterfactual outcome generation and better-decision simulation belong exclusively to Stage 12.
