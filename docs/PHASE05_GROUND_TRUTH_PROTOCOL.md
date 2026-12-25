# RE:PLAY Phase 0.5 — Independent Ground-Truth Protocol

## Purpose

This protocol measures calibration against landmarks selected by a human independently of the calibration predictions. Calibration overlays and predicted keypoints must not be visible while placing labels. The benchmark is evaluation-only and must never be passed into calibration fitting, threshold selection, or model training.

## Registered smoke benchmark

`outputs/validation/phase05/benchmark_v1/benchmark_manifest.json` registers the three videos actually present in `data/test`, including SHA-256 hashes, frame counts, frame rates, resolutions, calibration artifacts, predicted cut artifacts, candidate frames, and source-level splits:

| Source | Split | Frames | Resolution | Role |
|---|---|---:|---:|---|
| `sample_match` | development | 750 | 1920×1080 | Annotation practice and later development-only threshold analysis |
| `known_true_replay` | validation | 2,125 | 640×360 | Model/strategy comparison without test tuning |
| `broadcast_replay_test` | held-out test | 4,764 | 1920×1080 | Frozen final evaluation only |

The filenames are not truth labels. Stadium identity, exact source pitch dimensions, camera intrinsics, and camera pose are unknown. No fixed-camera video exists locally, so fixed-camera performance is not measurable in this benchmark.

## Coordinate convention and geometry

Annotations use the existing RE:PLAY pitch convention:

- origin: center spot;
- X: pitch length, −52.5 m to +52.5 m in the nominal model;
- Y: pitch width, −34 m near touchline to +34 m far touchline;
- Z: upward, unused for planar landmarks.

The landmark catalog includes corners, halfway/touchline intersections, center spot/circle intersections, penalty spots, penalty-area corners, and goal-area corners. Values come from the repository’s canonical 105×68 m pitch model. For each source this geometry is marked `assumed_unverified_for_source`, not verified stadium geometry. Pixel reprojection error may be reported against semantic landmarks. Meter-scale ground error remains unavailable until source pitch dimensions and their provenance are verified.

## Annotation rules

1. Use the raw video frame with no predicted overlay.
2. Select only a semantic landmark whose identity is unambiguous.
3. Do not infer a hidden intersection from line continuation unless the protocol is amended to allow it.
4. Skip occluded, blurred, or ambiguous landmarks; never guess.
5. Set confidence to `high`, `medium`, or `low` based on image localization, not model agreement.
6. Tag relevant conditions such as `partial_pitch`, `zoom`, `pan_tilt`, `weak_lines`, `occlusion`, or `camera_cut` only after visual review.
7. Mark a frame `validated` only after checking every point at zoom and recording the annotator.
8. Prefer two annotators and adjudication for validation/test frames. Preserve both raw annotations if multi-annotator support is added.
9. A failure category requires a written evidence note. Use `unknown_cause` when evidence cannot discriminate causes.

The JSON record is:

```json
{
  "frame_id": 120,
  "landmarks": [
    {
      "landmark_id": "halfway_far_touchline",
      "image_x": 845.0,
      "image_y": 430.0,
      "pitch_x": 0.0,
      "pitch_y": 34.0,
      "annotation_confidence": "high"
    }
  ],
  "camera_cut_before": false,
  "review": {"status": "validated", "annotator": "initials", "notes": ""}
}
```

## Camera-cut labels

Cut precision/recall requires dense review ranges, not sparse selected frames. Add records under each video’s `cut_review_ranges`:

```json
{"start_frame": 0, "end_frame": 749, "cut_frames": [123, 456], "status": "validated"}
```

Every boundary in the declared inclusive range must be inspected. `cut_frames` means the first frame after the edit. The evaluator ignores incomplete ranges.

## Annotation interface

The Tk interface uses only Python, Tk, and OpenCV. It supports video-frame seeking, mouse-wheel zoom, semantic landmark selection, click/update, deletion, confidence, cut labeling, tags, notes, validation state, and atomic JSON saving.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_phase05_benchmark.py `
  --output-dir outputs/validation/phase05/benchmark_v1

.\.venv\Scripts\python.exe scripts/phase05_annotation_tool.py `
  --manifest outputs/validation/phase05/benchmark_v1/benchmark_manifest.json `
  --annotations outputs/validation/phase05/benchmark_v1/ground_truth_annotations.json `
  --source-id sample_match
```

Repeat with `known_true_replay` and `broadcast_replay_test`. Annotation completion is a human review task; launching the tool does not itself create ground truth.

## Leakage controls

- Split by whole source video, never random frames.
- Tune only on `development`.
- Use `validation` to compare locked alternatives.
- Open `held_out_test` results only after strategy/configuration freeze.
- Do not show prediction overlays during point placement.
- Increment `annotation_version` after changes; never overwrite a frozen version without archiving it.
- Preserve video, calibration, cut, config, code, and annotation hashes with every run.

## Expansion plan

The larger frozen set should contain 10–20 independently sourced clips split by match and preferably stadium, including fixed elevated, fixed oblique, PTZ broadcast, partial pitch, occlusion, shadow/floodlight, weak markings, and camera cuts. No such additional footage is claimed to exist in the repository.
