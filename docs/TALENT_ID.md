# RE:PLAY Talent ID — Live Practice Assessment

## Goal

Live detection of players during **practice**, with rolling per-player statistics, role-aware analysis, weak spots, improvement recommendations, and optional position/role-change suggestions.

This is **not** a single end-to-end model. It is a **Talent Assessment Pipeline** on top of the existing RE:PLAY stack.

## Architecture

```
Practice camera / video
        ↓
YOLO11m (existing) — players, GK, referee, ball
        ↓
Tracker + OSNet (existing) — stable identity
        ↓
RTMPose (new adapter) — body orientation, balance, kicking form, COD
        ↓
Pitch calibration (existing) — metric coordinates
        ↓
Ball + tactical + decision features (existing Stages 8–11)
        ↓
Live feature vector per player
        ↓
Rule-weighted scorer (now) / XGBoost (when trained)
        ↓
RE:PLAY Talent ID live cards
        ↓
Strengths · Weak spots · Recommendations · Role-change trials
```

## Module layout

| Path | Role |
|------|------|
| `replay/talent_id/schemas.py` | Feature vector, live card, dimensions |
| `replay/talent_id/config.py` | Session config + **position-specific dimension weights** |
| `replay/talent_id/pose.py` | Pose backends (`stub`, `rtmpose` adapter) |
| `replay/talent_id/features.py` | Live rolling feature aggregator |
| `replay/talent_id/scorer.py` | Rule-weighted + XGBoost hook |
| `replay/talent_id/recommendations.py` | Weak-spot drills + role-change guards |
| `replay/talent_id/live.py` | Live session + artifact dry-run runner |
| `replay/talent_id/analysis/talent_scorer.py` | Feature-vector scorer with optional XGBoost/SHAP explanations |

## Talent ID dimensions

| Dimension | Example |
|-----------|---------|
| Technical | 84 |
| Tactical | 72 |
| Physical | 91 |
| Decision Making | 68 |
| Movement / Mechanics | 79 |
| Defensive Awareness | 61 |
| Potential | 86 |

**Weights differ by position.** Example: RW emphasizes speed / dribbling / off-ball; CB emphasizes defensive awareness / positioning / decisions.

## Feature vector (per player)

`max_speed`, `acceleration`, `deceleration`, `sprint_count`, `change_of_direction`, `pass_accuracy`, `pass_speed`, `first_touch_error`, `ball_control_score`, `dribble_success`, `weak_foot_usage`, `shot_accuracy`, `pressure_success`, `decision_quality`, `passing_lane_usage`, `support_positioning`, `off_ball_movement`, `space_creation`, `defensive_positioning`, `reaction_time`, `body_orientation`, `balance_score`, `movement_efficiency`

Many technical fields stay `null` until ball-event / pose fusion is richer; the scorer ignores missing features and lowers confidence.

## Feature-vector scorer

The analysis scorer accepts the 23-feature `FeatureVector` directly:

```python
from replay.talent_id.analysis import TalentScorer

scorer = TalentScorer()
score = scorer.score(feature_vector)
```

It uses a saved XGBoost model from `models/talent_scorer.json` when XGBoost and
SHAP are installed. Without those optional packages or a saved model, it uses
the role-profile weighted fallback. Bootstrap an optional model with:

```python
scorer.train_on_synthetic(n=3000)
```

Synthetic training is only a bootstrap proxy; it should be replaced with
labelled assessment data before using the model for player decisions.

## CLI

```bash
# Dry-run live loop from existing GameState artifacts (no camera required)
python -m replay talent-id run --max-frames 300

# Custom session + output
python -m replay talent-id run --session practice_rw_drill --out outputs/practice_live/talent_id --max-frames 500
```

Artifacts:

- `outputs/practice_live/talent_id/live_snapshots.jsonl` — rolling snapshots
- `outputs/practice_live/talent_id/latest_cards.json` — newest live cards
- `outputs/practice_live/talent_id/talent_id_run.json` — run summary

## Roster / positions

Pass assigned roles via config `roster` so scoring is position-aware:

```python
TalentIDConfig(
    roster={
        "track_12": {"position": "RW", "display_name": "Ahmed Hassan", "player_id": "ahmed"},
        "jersey_7": {"position": "CB", "display_name": "Omar"},
    }
)
```

## Live camera (next)

`LiveTalentIDSession.process_frame(...)` is the real-time API. Wire:

1. OpenCV / camera capture
2. Existing detect → track → (optional jersey) → pitch project
3. RTMPose worker in `external/replay-pose`
4. Call `process_frame` every frame; read `latest_cards.json` for UI

Direct `camera_index` capture is intentionally not silently faked — use the dry-run path until the camera loop is connected.

## Why XGBoost later

Final inputs are structured numbers (speed, pass %, decision score, …). XGBoost fits that table; SHAP can explain why a score moved. Until a labeled practice dataset exists, **rule-weighted** scoring with position weights is the default.
