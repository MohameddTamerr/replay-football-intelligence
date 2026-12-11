# RE:PLAY Phase 0.6 Benchmark Readiness

## Outcome

The development annotation queue and tooling are ready for human landmark entry. Calibration accuracy is **not yet measured**: the ground-truth file remains an empty template and all evaluation results correctly remain unavailable until a reviewer supplies genuine labels.

The annotation interface preserves frame navigation, wheel zoom, semantic selection, click-to-place/update, deletion, atomic save/restore, frame metadata, and confidence. Phase 0.6 adds direct queue/frame navigation, landmark row selection for correction, visibility labels, source/frame/shot and coordinate provenance, an insufficient-observability flag and reason, live QC feedback, and validation blocking for schema errors. It never displays predicted calibration.

## Reproducible annotation queue

Source: `sample_match`, 750 frames, 25 fps, 1920×1080, one current shot (`seg_000`). The queue contains 12 fixed uniform temporal strata and eight stress frames. Six stress frames are selected from image-only turf, marking, vertical-coverage, and optical-flow extrema sampled every five frames. Two are prior large-motion audit candidates. Thus 18/20 selections do not consult calibration outputs; none uses correctness labels.

| Frame | Time (s) | Class | Selection reason |
|---:|---:|---|---|
| 0 | 0.00 | representative | temporal stratum 1/12 |
| 68 | 2.72 | representative | temporal stratum 2/12 |
| 85 | 3.40 | stress | extreme image-condition proxy |
| 96 | 3.84 | stress | prior large inter-sample motion review candidate |
| 110 | 4.40 | stress | high camera-motion proxy |
| 120 | 4.80 | stress | prior large inter-sample motion review candidate |
| 136 | 5.44 | representative | temporal stratum 3/12 |
| 150 | 6.00 | stress | wide vertical pitch-coverage proxy |
| 185 | 7.40 | stress | tight vertical pitch-coverage proxy |
| 204 | 8.16 | representative | temporal stratum 4/12 |
| 272 | 10.88 | representative | temporal stratum 5/12 |
| 340 | 13.60 | representative | temporal stratum 6/12 |
| 409 | 16.36 | representative | temporal stratum 7/12 |
| 477 | 19.08 | representative | temporal stratum 8/12 |
| 545 | 21.80 | representative | temporal stratum 9/12 |
| 580 | 23.20 | stress | low pitch-visibility proxy |
| 590 | 23.60 | stress | weak marking-visibility proxy |
| 613 | 24.52 | representative | temporal stratum 10/12 |
| 681 | 27.24 | representative | temporal stratum 11/12 |
| 749 | 29.96 | representative | temporal stratum 12/12 |

The exact method, metrics, video hash, timestamps, classes, and reasons are in `outputs/validation/phase06/annotation_queue_v1/selection_manifest.json`. The contact sheet was visually reviewed and contains no prediction overlay.

## Semantic annotation and geometry

The Phase 0.6 catalog is generated from `PitchModel.get_landmarks()` and exposes 29 established points:

- four pitch boundary corners;
- two halfway-line/touchline intersections and the center spot;
- four center-circle cardinal intersections;
- two penalty spots;
- all eight penalty-area corners, including goal-line and outer intersections;
- all eight goal-area corners, including goal-line and outer intersections.

The coordinate convention is `replay.pitch.center.xy-m.v1`: origin at the center spot, X along pitch length from left goal to right goal, Y from near to far touchline, in meters. A reviewer must not choose a semantic ID for an ambiguous marking.

The catalog currently uses 105×68 m canonical geometry, but those dimensions are explicitly `assumed_unverified_for_source`. Consequently, image reprojection error can be measured after annotation, while metric ground-plane error must remain unavailable until source-specific dimensions and their provenance are verified.

## Quality controls

The reusable validator checks schema version, duplicate video/frame/semantic keys, frames outside the selected queue, required fields, numeric coordinates, image bounds, pitch bounds, source/frame consistency, allowed confidence and visibility values, semantic-to-pitch-coordinate agreement, coordinate convention, pitch-dimension provenance, minimum geometric diversity, collinearity, and concentration within less than 2% of image area. It also warns when an insufficient frame lacks a reason or contains landmarks. UI errors are shown immediately; a frame with schema errors cannot be saved as validated.

For a first meaningful development result, require at least **40 independently clicked landmarks: four geometrically diverse, non-collinear points on each of at least ten validated frames**, balanced across representative and stress frames. Annotating all 20 frames with at least four points each (80 landmarks) is preferred. More visible, unambiguous landmarks should be recorded rather than stopping at four. A single four-point frame is mathematically solvable but is not a meaningful benchmark.

## Calibration provenance and evaluation gates

`calibration_provenance.jsonl` is separate from `ground_truth_annotations.json`. For every selected frame it records backend, both homography directions, observed/propagated/held state, shot, cut flag, correspondence count, self-fit residual, confidence, failure/rejection reason, and hashes of the sparse and dense source artifacts. The annotation UI does not load or show this file.

After genuine validated labels exist, the evaluator reports independent image reprojection error, coverage, 3×3 image-region error, camera-condition error, confidence-versus-error, and diagnostic overlays. Ground-plane error stays gated on verified dimensions. Temporal residual accuracy requires consecutive validated frames sharing semantic landmarks in one shot; this sparse 20-frame queue alone does not satisfy that gate. Camera-cut accuracy requires independently reviewed cut ranges; `sample_match` currently has no cut and cannot establish cut-detection accuracy.

## Split integrity

The registered files have distinct SHA-256 hashes. Existing contact sheets show three visibly different matches and venues: the development clip has German-language stadium advertising and white/green kits; validation has a different stadium and red/blue kits; held-out footage is a LaLiga Real Madrid–Barcelona broadcast. No same-match overlap was observed. However, the MP4 containers contain no authoritative match IDs, so independence is high-confidence visual evidence, not formally verified provenance. If later metadata reveals overlap, re-split by verified `match_id` and keep every clip from one match in one split. The held-out clip must remain untouched during tuning.

## Exact Windows commands

From `C:\Users\user\Downloads\REPLAY`:

```powershell
python scripts\prepare_phase06_annotation_queue.py --output-dir outputs\validation\phase06\annotation_queue_v1
python scripts\phase05_annotation_tool.py --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json --annotations outputs\validation\phase06\annotation_queue_v1\ground_truth_annotations.json --source-id sample_match
python scripts\check_phase06_annotations.py --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json --annotations outputs\validation\phase06\annotation_queue_v1\ground_truth_annotations.json --output outputs\validation\phase06\annotation_queue_v1\annotation_qc.json
python scripts\run_phase05_evaluation.py --manifest outputs\validation\phase06\annotation_queue_v1\annotation_manifest.json --annotations outputs\validation\phase06\annotation_queue_v1\ground_truth_annotations.json --output-dir outputs\validation\phase06\evaluation_run_001
```

Use a new evaluation output directory for later runs to preserve history.

## Remaining blockers

1. A human reviewer must annotate and validate the selected frames; no artificial labels were created.
2. A second reviewer or adjudication pass is recommended for ambiguous/low-confidence points.
3. Source-specific pitch dimensions need authoritative verification before metric ground error is valid.
4. A separate consecutive-frame annotation sequence is needed for temporal accuracy.
5. Independently reviewed cut ranges from a multi-shot source are needed for cut accuracy.
6. Authoritative match IDs would upgrade the split-integrity conclusion from visual to provenance-verified.

