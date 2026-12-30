# RE:PLAY Phase 1 CV baseline

This benchmark evaluates the canonical RE:PLAY detection-to-game-state pipeline on SoccerNet Game State Reconstruction v1.3. No production source, model, threshold, or application configuration is changed. The exact baseline is RE:PLAY checkout `bcc30b1adcbe461ec5e3600036bd78cb676a6fbf`. The evaluator and data archive revisions are pinned in [config.json](config.json).

## Run from the RE:PLAY root

Use the existing project Python 3.11 environment and the existing `external/replay-det`, `external/replay-calib`, and `external/replay-track` environments, plus Git, FFmpeg, FFprobe, and NVIDIA SMI. The official evaluator is imported from a pinned source checkout. No extra package installation was required in the benchmark workspace. Dataset frames, labels, weights, predictions, video overlays, and third-party code must stay out of Git. Anything under `runs/` is ignored.

The official SoccerNet Hugging Face validation archive is public and the dataset card lists GPL-3.0. Fetching reads only the selected validation ZIP members by HTTP range and verifies member CRC on extraction. You can also pass an official ZIP via `--archive`. Retain the dataset under local access and follow the [dataset card](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024), [access instructions](https://github.com/SoccerNet/SoccerNet), and [task rules](https://github.com/SoccerNet/sn-gamestate/blob/main/ChallengeRules.md). These commands do not access test or challenge data.

```powershell
$py = '.\.venv\Scripts\python.exe'
$b = 'benchmarks/cv-baseline-v1'
git clone https://github.com/SoccerNet/sn-trackeval.git "$b/runs/sn-trackeval"
git -C "$b/runs/sn-trackeval" checkout --detach 9c25232f6f2b56c9f203f1eb55784ff1e97df683
& $py "$b/fetch.py" "$b/runs/dataset" --clips SNGS-021 SNGS-030 SNGS-042 SNGS-080 SNGS-094
& $py "$b/profile_inputs.py" "$b/runs/dataset" "$b/runs/pilot-input-profile.json"
& $py "$b/audit_overlap.py" "$b/runs/dataset" "$b/runs/prior-local-source-overlap.json" data/test/sample_match.mp4 data/test/known_true_replay.mp4 data/test/broadcast_replay_test.mp4
& $py -m pytest -q "$b/test_benchmark.py" --junitxml="$b/runs/benchmark-tests.xml"
$python = (Resolve-Path $py).Path
$checks = Join-Path (Resolve-Path "$b/runs") 'related-tests.xml'
git worktree add --detach "$b/runs/test-checkout" bcc30b1adcbe461ec5e3600036bd78cb676a6fbf
Push-Location "$b/runs/test-checkout"
try {
    & $python -m pytest -q tests/test_calibration_coordinates.py tests/test_cv41_coordinate_validation.py tests/test_cv40_broadcast.py tests/test_gamestate.py tests/test_ball_reliability.py tests/test_action_spotting.py --junitxml=$checks
} finally {
    Pop-Location
}
& $py "$b/infer.py" --dataset "$b/runs/dataset" --run "$b/runs/pilot-001"
& $py "$b/score.py" --dataset "$b/runs/dataset" --run "$b/runs/pilot-001" --trackeval "$b/runs/sn-trackeval" --name pilot-001
& $py "$b/report.py" "$b/runs/pilot-001/scores/pilot-001/results.json" "$b/REPORT.md"
```

Inference runs one sequence and stage at a time. Re-run the same inference command to resume verified completed stages. `--clip SNGS-080` selects one sequence for a smoke run. Scoring requires a fresh `--name`. A subset score must explicitly repeat `--clip` for each included sequence. Results live in `runs/pilot-001/scores/pilot-001/results.json`. The results folder also contains official TrackEval CSVs, per-clip box overlays, and both prediction formats. Per-stage source artifacts and `execution.json` remain in each clip directory. The inference timer sums elapsed Stage 2–6 stage times, separate from packaging, scoring, overlays, and earlier cached runs. RSS is the sampled sum across the Python process tree. VRAM is sampled on device 0 and includes other device occupants. The detector also reports its own allocator peak. Sampling can miss transient spikes.

For the full 59-clip validation split, use the same commands with `fetch.py --all`, `infer.py --full`, and `score.py --full --name validation-001`. Use the same run directory to reuse verified pilot clips. This presumes the unchanged baseline has passed the pilot. Any later development or tuning should use a separate development split, with the official test split retained for final evaluation.

## Frozen split and model provenance

The pilot was locked before running inference. Clip selection uses official validation IDs and scene metadata. Bounding-box overlap at IoU 0.15 is an occlusion proxy. Camera motion is a one-second affine background-motion proxy and has no role in inference or metric calculation.

| Clip | Match | Clip context | Median human height | Human overlap | Camera motion P90 |
| --- | --- | --- | ---: | ---: | ---: |
| SNGS-021 | 2 | Kick-off | 107 px | 12.9% | 230 px/s |
| SNGS-030 | 2 | Direct free kick, crowding | 124 px | 35.2% | 146 px/s |
| SNGS-042 | 3 | Direct free kick, wider view | 80 px | 16.6% | 156 px/s |
| SNGS-080 | 5 | Yellow card sequence | 120 px | 21.8% | 337 px/s |
| SNGS-094 | 5 | Goal sequence, fastest camera movement | 108 px | 15.4% | 430 px/s |

The existing detector and pitch model cards name external Roboflow-derived training sets. One-second perceptual sampling found no near-duplicate pairs with the three previous local audit videos. See `runs/prior-local-source-overlap.json` for thresholds and nearest pairs. Complete third-party training-match provenance and an exhaustive training-image duplicate search were unavailable. Independence here refers to the SoccerNet annotations and the frozen RE:PLAY evaluation. Match-level independence from upstream pretraining remains unverified. [Detector card](https://huggingface.co/martinjolif/yolo-football-player-detection) · [Calibration card](https://huggingface.co/martinjolif/yolo-football-pitch-detection)

## Evaluation contract

- **Input and time.** FFmpeg remuxes the official 1080p JPEGs into an AVI without recompression. FFprobe checks every packet SHA-256 against its source JPEG and checks its presentation time. SoccerNet filenames start at 1. RE:PLAY starts at 0. The adapter binds the corresponding official image ID to each contiguous RE:PLAY row and checks all Stage 3, 4, and 6 timestamps.
- **Coordinates.** Both pitch frames use meters at the center spot and positive X to the right. RE:PLAY learned calibration uses positive Y toward the far touchline. SoccerNet uses negative Y toward that touchline. The adapter applies `(x, -y)` and reports independent metric error against SoccerNet camera-derived labels. It does not fit a transform to model errors. The official Gaussian comparison uses the midpoint of the encoded footprint. The adapter repeats the known anchor in all three required fields and preserves rejected positions as absent. [Official pitch geometry](https://github.com/SoccerNet/sn-gamestate/blob/1c958345067218297d221e45e1a6405f975f83e0/plugins/calibration/sn_calibration_baseline/soccerpitch.py)
- **Detection.** The scorer uses raw Stage 3 detections and official image boxes on person-labeled frames. It reports per-class 101-point AP, mAP at IoU 0.50 and 0.50–0.95, and precision and recall at IoU 0.50 using all retained boxes at frozen detector thresholds. Classes without positive labels do not enter mAP and retain prediction/count diagnostics. Ball AP is supplemental. GSR has no separate flag certifying ball annotation exhaustiveness on every frame. The Stage 4 ball recall and output coverage use frames with at least one ball box. The scorer stops if it encounters nonempty ignore regions whose scoring policy has not been verified.
- **Tracking.** Official SoccerNet TrackEval is run in image IoU space with attributes disabled on Stage 4 human tracks, including inferred boxes. It reports HOTA, DetA, AssA, IDF1, and CLEAR ID switches. The official dataset reader requires person, camera, and pitch labels for its evaluated frames. IDs are local to each prediction clip. Metric matching uses image IoU and track association.
- **Localization and calibration.** Localization measures Stage 6 emitted coordinates against the official smoothed pitch points on class-agnostic, one-to-one 2D IoU matches at 0.50. Coverage is scored estimates divided by all eligible labeled reference humans. Calibration isolates the homography by projecting the official GT box bottom center and comparing with official `bbox_pitch_raw`, independent of predicted detection and tracking. Record direct, interpolated, held, and unavailable coverage separately. Both reference position sets come from dataset camera annotation and are subject to its error.
- **Roles, teams, and jersey numbers.** Roles are the Stage 6 human classes. Anonymous `TEAM_A` and `TEAM_B` labels are aligned to left/right using predicted goalkeeper position and affiliation only. The adapter needs at least ten observed valid samples for a goalkeeper track with median X at least 25 m from center, rejects conflicting evidence, and assigns the opposite side to the other cluster when only one side is anchored. Unresolved sides and unconfirmed jerseys remain null. Attribute denominators distinguish labeled, matched, known, unknown, and correct counts. A missing match counts against end-to-end accuracy and is reported separately from an unknown on a match.
- **Game state.** GS-HOTA uses the pinned official pitch evaluator and its default similarity and attribute requirements. The harness also runs diagnostic HOTA with position only, position plus role, and position plus role and team. The scores measure the sequential effect of those requirements on the same predictions and cannot be added as independent causal effects. It scores valid positions from the canonical Stage 6 timeline, including emitted inferred states. Inference provenance stays in original Stage 4/6 outputs and is counted separately.
- **Unavailable from GSR.** Team Ball Action Spotting mAP, complete action recall, and 3D ball accuracy require dedicated labels. The GSR clip selection event alone cannot evaluate the 12-class spotting pipeline. Stage 4 BallTracker executes as part of the baseline. The separate downstream ball reliability and T-DEED stages are outside the GSR output path.

## Repository audit

| Component | Frozen path or evidence | Benchmark implication |
| --- | --- | --- |
| CLI and configs | `replay/cli.py`, `configs/default.yaml` | The demo CLI hardcodes some sample paths. The harness uses the same stage runners with isolated outputs. |
| CV40/CV41 | `docs/CV40_FINAL_RECOMMENDATIONS.md`, `docs/CV41_FINAL_REPORT.md`, `docs/CV41_INDEPENDENT_EVALUATION.md` | Segmentation reviews, structural coverage, self-fit and marking alignment are existing diagnostics. CV41 shot-local materialization is exploratory. Official GSR clips are scored on the canonical pipeline with no experimental CV40/CV41 filtering. |
| Calibration | `docs/CALIBRATION_BACKENDS.md`, `outputs/validation/stage_02/validation.json` | Approved learned YOLO, CPU worker by its existing default, 2 Hz sampling, unchanged Stage 6 temporal calibration. Reused production backend approval records describe the sampled baseline. Benchmark results describe new clips. |
| Detection and tracking | `docs/DETECTION_BACKENDS.md`, `docs/TRACKING_BACKENDS.md`, `outputs/validation/stage_04/validation.json` | Frozen football YOLO with stride 1 and per-frame batching, approved identity-aware tracker with OSNet and the canonical BallTracker. Historical suspected switches are descriptive. |
| Identity and game state | `docs/PLAYER_IDENTITY_RELIABILITY.md`, `docs/GAMESTATE_RECONSTRUCTION.md` | Stage 5 uses existing kit and EasyOCR settings and the CLI's six crops per track. Stage 6 uses its existing schemas, gating, smoothing, and provenance verifier. |
| Ball and action spotting | `docs/BALL_TRACKING_REALITY_CHECK.md`, `docs/ACTION_SPOTTING.md`, `replay/ball_reliability/evaluator.py` | Local historical gates and ALIGNED predictions are insufficient as independent labels. Stage 7 is T-DEED Team Ball Action Spotting and its taxonomy differs from the clip-selection anchors. |
| Weights and environments | `runs/pilot-001/freeze.json` | Records baseline and benchmark input hashes, all five local checkpoint hashes, exact package versions across the isolated environments, and worker override variable names. The companion `runs/pilot-001/hardware-and-ocr.json` records the two existing EasyOCR checkpoint hashes and tool versions. The action and legacy ReID weights are inventoried even though they are outside the scored path. |

The Stage 5 source includes a historical audit override keyed to local track 149 and zero-based frames 742–744. That code can replace OCR text and confidence without checking the source clip. The baseline keeps the existing code and the scorer counts any activation in `identity_evidence.sample_specific_ocr_overrides`. Worker OCR evidence stays separate from the post-override evidence. A track number has no meaning across clips.

The historical Stage 6 provenance verifier also emits fixed sample counts in its manifest. Scoring counts modes from the actual per-frame Stage 6 output and uses separate source and run hashes.