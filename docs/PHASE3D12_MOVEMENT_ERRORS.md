# Phase 3D 1.2 — Movement Error Analysis

## Method

All 85 observed-to-observed transitions above 12 m/s were traced through the available chain:

`source pixels → bounding-box foot point → tracker key → per-frame homography → pitch coordinate → scenario sample`

The 12 m/s threshold is only a review trigger. The audit does not reject a sample merely for crossing it. For each event it records displacement, implied speed, acceleration, image-anchor motion in pixels and box heights, appearance similarity, pitch motion under the prior homography, and the coordinate change contributed by switching to the current homography.

Detection IDs, association costs/history, and stored camera-motion-compensation transforms are absent from this scenario export. That missing lineage prevents definitive association-level attribution.

## Classification

| Classification | Count | Confidence and interpretation |
|---|---:|---|
| Calibration/projection instability | 4 | Medium; homography-change component dominates image-motion component |
| Detection localization error | 4 | Low; image/foot-point change explains most pitch motion |
| Identity switch | 0 | None confirmed from available evidence |
| Temporal association error | 0 | None met the conservative evidence gate |
| Missing-observation artifact | 0 | The 85 triggers do not cross a long gap |
| Unknown / potentially physical | 77 | Insufficient evidence; preserved unchanged |

“Tracking-related” therefore means four low-confidence localization cases, not four independently verified tracker failures. Four events are calibration-related candidates. Seventy-seven remain unresolved.

## Highest-speed events

| Track | Frames | Distance / 40 ms | Speed | Decomposition |
|---|---|---:|---:|---|
| 13 | 140→141 | 2.707 m | 67.685 m/s | 2.678 m image/anchor component; 0.184 m homography component |
| 13 | 139→140 | 1.873 m | 46.82 m/s | image-space/anchor dominant |
| 14 | 147→148 | 1.773 m | 44.323 m/s | 1.766 m image/anchor; 0.088 m homography |
| 13 | 138→139 | 1.527 m | 38.19 m/s | image-space/anchor dominant |
| 15 | 92→93 | 1.477 m | 36.93 m/s | image-space/anchor dominant |

The largest event is not calibration-dominant. Its source foot point moves 17.81 px, producing 2.678 m under the previous homography, while the homography change contributes only 0.184 m. This is consistent with localization or association behavior, but the missing detector/association lineage prevents a definitive cause.

The four calibration-dominant candidates occur on tracks 22 and 29 around frames 128–131. For example, track 29 at F128→F129 moves only 4.59 px in image space while the homography change contributes 0.767 m, versus 0.284 m from image motion.

## Temporal trajectory integrity

The earlier audit identified 17 internal missing runs, led by track 31 (29 frames), track 29 (18 frames), and track 23 (14 frames). The viewer and both scenario outputs preserve these gaps. No long-gap interpolation or smoothing was added.

Machine-readable event ledger: `outputs/validation/phase3d12/movement_errors.json`.
