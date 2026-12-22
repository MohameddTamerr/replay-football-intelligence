# CV 4.1 Root-Cause Analysis

## Executive answer

The reported zero usable calibrations in continuous reconstruction was a confirmed schema/handoff defect. It was not a failure to estimate calibration for `sample_match`. The downstream diagnostic required a raw `homography_image_to_pitch` key that GameState v2 never emits. Calibration provenance and already projected metric entities were present.

## Ranked findings

| Rank | Classification | Finding | Scope / evidence | Repair |
|---|---|---|---|---|
| 1 | Confirmed root cause | Continuous runner conflated “matrix not duplicated into this game-state row” with “no calibration.” | All 750 rows; 63 direct, 682 interpolated, 5 held in source game state. CV40 `calibration_timeline.json` incorrectly said unavailable 750/750. | Keep upstream mode counts and raw matrix embedding as separate diagnostics. Implemented in `replay/continuous/runner.py`; regression test added. |
| 2 | Confirmed root cause | Continuous runner had no calibration artifact input. | Configuration only included video, game-state, cuts, identity map, and broadcast segments. | CV41 audit sidecar joins source-hashed video, game state, sampled calibration artifact, and CV40 segment data by frame/time; no production calibration change. |
| 3 | Confirmed observability limit | The compact calibration artifact does not preserve landmark coordinates, inlier masks, or point distribution. | These fields are absent for all 63 sampled results; for the other 687 frames there was no direct solve. | Future run should emit a versioned evidence sidecar; unavailable measurements stay null. |
| 4 | Confirmed risk, not cause of this 30 s result | Game-state calibration expansion interpolates/holds across frames without shot identity in `load_calibration_index`. | Sample-match CV40 manifest contains one trackable segment and zero cuts, so no observed cross-shot propagation there. Multi-shot use is unsafe absent shot-local reset/compatibility. | Must process each verified shot independently in an experimental path before using these artifacts for multi-shot reconstruction. No permissive fallback added. |
| 5 | Unverified hypothesis | Some projected player coordinates may be inaccurate despite accepted matrices. | Fitted residuals and independent line-overlap proxies are not manually labelled world coordinates; no independent landmark set was found. | Label independent visible landmarks; do not infer accuracy from coverage or smoothness. |
| 6 | Observed risk; false positive not confirmed | The native line solver returned estimates in UNKNOWN broadcast segments. | 10/43 UNKNOWN samples in `known_true_replay` and 27/137 in `broadcast_replay_test`; scene labels themselves are unreviewed and are not ground truth. | Keep these rows audit-only; independently review scene and pitch landmarks before reconstruction. |

## Reproducible trigger

For each row, CV40 effectively evaluated `if not row.get("homography_image_to_pitch"): state = UNAVAILABLE`. The source schema has only `calibration_status`, `calibration_source`, `calibration_mode`, and confidence. At frame 0 it reports `VALID/DIRECT`; frame 1 reports an accepted temporal mode, etc. The sampled matrix artifact at frame 0 exists separately. Thus the false-unavailable symptom deterministically reproduces for all 750 rows.

## Severity and limits

This bug falsified a calibration-availability diagnostic and blocked matrix inspection downstream. It did not itself alter coordinates, tracking, or the 3D viewer. A separate accuracy problem has not been established. CV41 therefore fixes reporting/handoff semantics but does not claim improved calibration accuracy.
