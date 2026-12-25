# RE:PLAY — Stage 5b Real Player Identity and OCR Reliability Evaluation

## 1. Verified identity/OCR architecture

Stage 5 selects temporally diverse player crops (up to a configured limit), estimates crop quality/orientation, extracts an upper/mid-back torso ROI, applies bilateral filtering, CLAHE, unsharp masking and upscaling, then calls `external/jersey_ocr_worker.py`. `JerseyTrackletAggregator` combines valid frame observations using OCR confidence, crop quality and orientation-weighted votes. It requires temporally independent multi-frame agreement for `CONFIDENT`; conflicts, weak one-frame readings, and absent evidence resolve to a nullable jersey number.

Team affiliation is independent torso-kit feature clustering with referee isolation; it is useful as a roster compatibility gate, not a person identifier. OSNet features are available through the Stage 4 ReID cache/extractor, but Stage 5b uses them only as support across previously assigned, non-overlapping fragments. `Stage5BIdentityEngine` combines the resulting team/jersey evidence with roster availability, optional ReID continuity, weak calibration-gated role context, camera-cut suppression, and global temporal exclusion. It does not consume a live roster automatically and does not assign a player from appearance alone.

## 2. Roster and real ground-truth status

Repository inspection found no verified real match roster, player identity annotation, lineup, or substitution feed for any supplied video. The only roster is explicitly synthetic (`tests/fixtures/stage5b_synthetic_roster.json`). Therefore real player identification, identity precision/recall, and OCR accuracy remain **blocked**, not failed or passed.

## 3. OCR evidence observations (unlabelled)

New review artifacts: `outputs/validation/stage5b_real_identity_20261016/<video>/ocr_evidence_inventory.json` and `identity_ground_truth_template.json`.

| Video | Human tracklets | With OCR evidence | With valid number candidate | Conflicting aggregate | Interpretation |
|---|---:|---:|---:|---:|---|
| `sample_match` | 164 | 143 | 34 | 5 | Many sampled crops, but most do not yield a valid digit; conflicts must remain non-identity evidence. |
| `known_true_replay` | 120 | 9 | 4 | 1 | Low-resolution source has very sparse usable OCR evidence. |
| `broadcast_replay_test` | 27 | 25 | 6 | 1 | Recovered 189-frame slice only; it is not full-video evidence. |

These counts are observations, not accuracy. OCR confidence is a model score, not a calibrated probability. Existing aggregated number/status, crop references, frame IDs, quality scores and candidate votes are exported per track for manual inspection.

## 4. Ground-truth annotation workflow

`replay/identity/evaluation.py` introduces the human-only `IdentityGroundTruthRecord` contract:

```json
{
  "video_id": "sample_match",
  "frame_id": 123,
  "timestamp_ms": 4920,
  "track_id": 42,
  "team": "TEAM_A",
  "visible_jersey_number": null,
  "verified_player_id": null,
  "jersey_visibility": "not_visible",
  "identity_certainty": "unverified",
  "camera_cut_boundary": false,
  "notes": null
}
```

Human reviewers must set `jersey_visibility: readable` only if they enter a visible number, and `identity_certainty: verified` only if they enter a verified player ID. The templates deliberately retain model fields only as review aids; they are not labels. `evaluate_identity_labels` returns jersey coverage/accuracy and confirmed-identity precision/recall only where those human labels establish denominators. IDF1 and identity consistency remain unavailable without frame-level multi-track reference identity data.

## 5. Persistence and fusion evaluation

Synthetic regression coverage confirms: no-roster unknown output; multi-frame jersey/roster linkage; simultaneous identity exclusion; no appearance-only assignment; roster availability/substitution bounds; and camera-cut suppression of ReID/motion bridging. The controlled synthetic roster integration produced one synthetic confirmed mapping for existing track 192, not a real player claim.

Real persistence cannot be measured: no verified identities associate track fragments, occlusions, reappearances or cuts with the same physical player. The Stage 5b evidence inventories and camera-cut field now provide the data-entry path required to measure it later.

## 6. Ablations and metrics status

No labelled data exists for meaningful OCR, player-identity, or signal-ablation metrics. Consequently no weight tuning or model changes were made. The correct current baseline is: roster absent → no real assignment; identity state remains `UNKNOWN`. When annotations arrive, compare roster+jersey against roster+jersey+ReID/continuity using the same reviewed frame labels, tracking false confirmed assignments explicitly.

## 7. Exact changes and regression result

- `replay/identity/evaluation.py`: annotation schema and conservative metrics.
- `replay/identity/__init__.py`: exports evaluation API.
- `scripts/prepare_stage5b_real_identity_review.py`: emits three isolated evidence inventories/templates.
- `tests/test_identity_evaluation.py`: guards label semantics and unavailable/labelled metric behavior.
- `docs/STAGE_5B_REAL_IDENTITY_EVALUATION.md`, `docs/STAGE_CHANGELOG.md`.

Executed regression command:

```powershell
.\.venv\Scripts\pytest.exe tests\test_identity_evaluation.py tests\test_stage5b_identity.py tests\test_identity.py tests\test_tracking.py -q
```

Result: **63 passed**. The count is for this command and is not a real-video accuracy result.

## 8. Next priority

Acquire match-provenanced roster/substitution data and have a reviewer label a stratified sample of the exported crops: readable digits, conflict cases, no-evidence tracks, cut boundaries, and known fragment/reappearance pairs. Only then run the supplied evaluator and consider any adjustment to Stage 5 OCR or Stage 5b fusion.
