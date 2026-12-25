# CV 4.1 Calibration Architecture Audit

Date: 2026-10-19. This audit is isolated from production detector, tracker, and calibration defaults.

## Data flow and owners

| Stage | Implementation / contract | Data and failure boundary |
|---|---|---|
| Video decode / frame IDs | `replay/data/video_reader.py`, `VideoReader` | Source frame index and millisecond timestamp are emitted from decoded frames. Sample match is CFR 25 FPS, 750 frames, 1920×1080, 30.00 s. |
| Shot / broadcast segmentation | `replay/broadcast/shot_detector.py`, `replay/broadcast/runner.py`; experimental CV40 sidecar `replay/cv40/broadcast.py` | Sample match CV40 manifest is source-hash matched, one segment, zero cuts. The 85 s and 190.56 s sources have multiple segments/cuts; scene categories remain unreviewed. |
| Pitch evidence / landmark detection | `replay/calibration/backends/learned_pitch_calibrator.py` and isolated `external/pitch_calibration_worker.py`; legacy geometry `backends/pitch_line_calibrator.py` | Learned backend uses local 32-keypoint YOLO pitch weights through an isolated Python worker. Source artifact keeps counts and aggregate scores but not per-landmark coordinates/inlier masks. |
| Homography estimate / contract | `replay/schemas/calibration.py:CalibrationResult`; `replay/calibration/backends/*` | Contract is pixel `(u,v)` to metric pitch `(X,Y)` and inverse. A successful result requires both 3×3 matrices. |
| Geometric rejection | `replay/calibration/homography_validator.py`, `replay/gamestate/coordinate_system.py` | Structural matrix validation rejects malformed/singular/ill-conditioned matrices; learned fit residual is on fit points and is not an independent world-coordinate error. |
| Temporal calibration | `replay/calibration/sequence_runner.py`; `replay/gamestate/reconstructor.py:load_calibration_index` | Sequence runner can interpolate when configured. GameState reconstruction additionally interpolates/holds matrices across source frames; this loader has no shot-ID argument. Do not use this path across broadcast cuts. Sample match has no detected cuts, but multi-shot sources require shot-segmented processing. |
| Game-state generation | `replay/gamestate/reconstructor.py`, `replay/schemas/gamestate.py:GameStateFrame` | Stores `calibration_status/source/mode/confidence` and projected entities/ball. It does **not** serialize the raw homography matrix. |
| Continuous materializer | `replay/continuous/runner.py`, `scripts/run_continuous_reconstruction.py` | Packages source rows and preserves original frame/timestamp order. Previously treated the absent matrix field as calibration unavailable even when game-state calibration provenance was valid. CV 4.1 corrects this reporting distinction and separately reports whether a matrix is embedded. |
| 3D export | `replay/scenario/`, `scripts/export_3d_scenario.py`, `viewer/tactical-3d/` | Consumes metric coordinates; no renderer/default changes made in CV 4.1. |

## Confirmed handoffs

1. The sampled calibration artifact has 63 rows (frames 0…744 at 12-frame / 480 ms intervals) and each row has an image-to-pitch and pitch-to-image matrix.
2. The 750-row source game state has 63 `DIRECT`, 682 `INTERPOLATED`, and 5 `HELD` rows, all marked `VALID`; its matrix is omitted by the declared GameState v2 schema.
3. The CV40 materializer checked `row.homography_image_to_pitch`, a field not in that schema, and rewrote the 750 valid upstream modes as `UNAVAILABLE`. This was a diagnostic integration defect, not evidence the upstream calibrator returned no homographies.
4. The continuous runner accepted no calibration artifact input, so it could not independently inspect matrix quality even though player/ball metric coordinates were already materialized upstream.

## Coordinate conventions

Image pixels use `(u, v)` with origin at the top-left; canonical pitch coordinates use meters, center-spot origin `(0,0)`, X along the 105 m length and Y along the 68 m width. The image-to-pitch transform is `H_i2p`; the inverse direction is `H_p2i`. Source timestamps remain absolute source time (`timestamp_ms`); frame/FPS clock cross-checks are diagnostics only. Synthetic coordinate checks are in `outputs/validation/cv41/coordinate_system_tests.json`; they verify math, not real-video accuracy.

## Main architecture gap

Calibration estimates and sampled matrices exist; raw evidence needed to debug every frame does not. In particular, selected artifacts omit pixel landmark locations, inlier masks, feature/line geometry, and resize/crop/letterbox transforms. Consequently a retrospective 750-frame table can distinguish direct sampled estimates from propagated states and inspect matrices, but cannot truthfully populate missing per-frame detections or independently validate 687 propagated frames. A new versioned calibration-evidence artifact is required for future runs; production schemas are unchanged here.
