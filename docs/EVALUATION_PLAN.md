# RE:PLAY Phase 0 — Evaluation and Dataset Plan

## Implemented evaluation foundation

`scripts/run_phase0_evaluation.py` reads persisted calibration JSON/JSONL/CSV/Parquet and tracking JSONL. It writes:

- `evaluation.json`: versioned metric results, explicit unavailable metrics, source paths, SHA-256 hashes, invocation, and runtime provenance;
- `calibration_transitions.csv`: projected-anchor motion between calibration samples;
- `tracking_teleports.csv`: consecutive-frame image displacement review triggers.

Prediction-only diagnostics are labeled `diagnostic_only`. They must not be reported as accuracy.

## Metric definitions and availability gates

| Metric | Definition | Required evidence | Current status |
|---|---|---|---|
| Calibration success rate | Valid independently checked solution / evaluated frames | Predictions plus validity policy | Available structurally; not accuracy |
| Fitted reprojection residual | Error on fit correspondences | Predicted/fitted correspondences | Available; self-fit only |
| Ground-position error | Euclidean pitch-meter error after image→pitch projection | Independent image/pitch point pairs | Unavailable |
| Temporal consistency | Projected anchor displacement/acceleration with source-state and cut boundaries | Per-frame calibration and cuts | Partial diagnostic |
| Drift | Difference from annotated camera/landmarks over time | Temporal calibration ground truth | Unavailable |
| Failure categories | Count by normalized failure/source state | Per-frame result and rejection reason | Available where persisted |
| Calibration runtime | Wall time / evaluated frames | Matching backend run metadata | Available for persisted runs |
| HOTA | Standard TrackEval HOTA on identical detection protocol | Complete frame-level boxes and identities | Unavailable |
| IDF1 | Identity F1 under documented matching threshold | Complete frame-level boxes and identities | Unavailable |
| Identity switches | GT identity matched to changing predicted IDs | Complete identity annotations | Unavailable |
| Fragmentation | GT trajectory interrupted in prediction | Complete identity annotations | Unavailable |
| Detection recall | Matched GT detections / GT detections | Complete box annotations | Unavailable |
| Teleport diagnostics | Consecutive same-track image/world jump above threshold | Predictions only | Available as review trigger |
| Tracking runtime | Persisted Stage 4 time / frames | Matching run manifest | Available |

Smoothness is never substituted for HOTA, IDF1, switches, fragmentation, or recall.

## Ground-truth formats to add

Calibration annotations should use a reviewed JSON file with frame records and points:

```json
{
  "schema_version": "replay.calibration-ground-truth.v1",
  "video_sha256": "...",
  "frames": [
    {
      "frame_id": 120,
      "points": [
        {"landmark_id": "center_spot", "image_xy": [1012.4, 463.2], "pitch_xy": [0.0, 0.0], "visibility": "visible"}
      ],
      "camera_cut_before": false,
      "review": {"annotators": 2, "adjudicated": true}
    }
  ]
}
```

Tracking annotations should use MOTChallenge-compatible files plus a manifest defining class filters, ignore regions, frame numbering, image dimensions, visibility, and the IoU/TrackEval configuration. Add a tested adapter rather than guessing from Stage 5 identity templates.

## Smoke-test dataset

Start with 6 short clips, each 20–40 seconds:

1. existing `sample_match.mp4`: broadcast, main view, pan/zoom;
2. existing `known_true_replay.mp4`: long replay/broadcast sequence despite its name—“known_true” is not annotation proof;
3. existing `broadcast_replay_test.mp4`: camera cuts and replay transitions;
4. one fixed elevated full-width club camera clip;
5. one fixed low/oblique camera clip with partial pitch;
6. one difficult clip with shadows/floodlights, occlusion, and zoom or crop change.

For each, annotate 20–30 calibration frames, dense tracking for at least 10 seconds, all cut boundaries, and visible/occluded states. The repository currently contains only the first three videos and no completed accuracy labels; clips 4–6 must be sourced and licensed before claims are made.

## Frozen validation set

Target at least 24 clips across:

- 6+ stadiums and multiple competitions;
- high/medium/low camera heights;
- central and oblique viewing angles;
- balanced broadcast and fixed modes;
- static, slow/fast pan, tilt, and zoom;
- full, half, and small partial pitch visibility;
- sparse and crowded occlusion regimes;
- daylight, shadow, floodlight, rain/haze, and compression variants.

Split by match **and stadium**. No frame from a held-out match or stadium may influence thresholds, correspondence rules, model selection, or confidence calibration. Freeze video hashes, annotation version, and evaluation configuration.

## Acceptance reporting

Every run must include:

- git commit and dirty-state indicator;
- configuration and model hashes;
- video and annotation hashes;
- exact command and environment;
- per-frame predictions, source states, failures, and timings;
- aggregate metrics with confidence intervals by clip and camera mode;
- failure slices for cuts, zoom, partial pitch, lighting, and occlusion;
- explicit `unavailable` values rather than zero or proxy substitution.

## Exact reproduction commands

```powershell
.\.venv\Scripts\python.exe scripts/run_phase0_evaluation.py `
  --output-dir outputs/validation/phase0/sample_match `
  --calibration outputs/validation/stage_02/calibration.json `
  --tracks outputs/sample_match/tracking/tracks.jsonl `
  --calibration-runtime outputs/validation/stage_02/calibration_metrics_baseline_b.json `
  --tracking-runtime outputs/sample_match/tracking/tracking_run.json

.\.venv\Scripts\python.exe -m pytest tests/test_phase0_evaluation.py -q
```

When annotations exist, add `--calibration-ground-truth <path>` and, after a validated MOT adapter is implemented, `--tracking-ground-truth <path>`.
