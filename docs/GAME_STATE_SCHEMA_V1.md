# RE:PLAY Unified Game-State Schema V1

## Contract goals

The output is camera-mode neutral, versioned, engine neutral, and frame oriented. Every state must distinguish direct observation from inference and simulation. Coordinates use meters with origin at pitch center: +X toward the physical right goal in the canonical model, +Y toward the far touchline, +Z upward. Team attacking direction is separate and may change by period.

The transport format is JSONL for streaming and Parquet for analytics. A match manifest carries stable metadata; one frame record carries time-varying state. Unity/Unreal consumers should deserialize the contract rather than read internal tracker artifacts.

## Manifest

```json
{
  "schema_version": "replay.game-state.v1.0.0",
  "match_id": "match-uuid",
  "source": {
    "video_id": "sha256:...",
    "uri": "relative/or-managed-uri",
    "camera_id": "main-01",
    "camera_mode": "broadcast_dynamic",
    "resolution_px": [1920, 1080],
    "nominal_fps": 25.0,
    "timebase": [1, 1000]
  },
  "coordinate_system": {
    "id": "replay.pitch.center.xy-m.z-up.v1",
    "units": "meter",
    "handedness": "right",
    "pitch_length_m": 105.0,
    "pitch_width_m": 68.0,
    "origin": "center_spot",
    "axes": {"x": "length_right", "y": "width_far", "z": "up"}
  },
  "models": [],
  "provenance": {"git_commit": null, "dirty": true, "config_sha256": "..."}
}
```

`camera_mode` is one of `broadcast_dynamic`, `fixed`, `fixed_periodic_refresh`, or `unknown`.

## Frame record

```json
{
  "schema_version": "replay.game-state.v1.0.0",
  "match_id": "match-uuid",
  "frame_index": 120,
  "timestamp_ms": 4800,
  "period": null,
  "shot_id": 3,
  "camera": {
    "camera_id": "main-01",
    "strategy": "broadcast_temporal_v1",
    "epoch_id": "shot-3",
    "state": "tracked",
    "valid": true,
    "image_to_pitch_homography": [[1,0,0],[0,1,0],[0,0,1]],
    "pitch_to_image_homography": [[1,0,0],[0,1,0],[0,0,1]],
    "intrinsics": null,
    "distortion": null,
    "rotation_world_to_camera": null,
    "translation_world_to_camera_m": null,
    "confidence": 0.73,
    "uncertainty": {
      "type": "empirical_quantiles",
      "ground_error_p50_m": null,
      "ground_error_p95_m": null
    },
    "diagnostics": {
      "correspondence_count": 11,
      "inlier_count": 9,
      "self_fit_reprojection_error_px": 2.4,
      "failure_category": null,
      "source_frame_index": 120
    },
    "provenance": {"origin": "observed", "backend": "learned_yolo_pitch_baseline", "artifact_sha256": "..."}
  },
  "players": [
    {
      "entity_id": "player:home:unknown:track-18",
      "track_id": "18",
      "player_id": null,
      "identity_state": "unknown",
      "team": {"id": "home", "confidence": 0.91, "origin": "inferred"},
      "role": "player",
      "jersey_number": {"value": null, "confidence": null, "origin": "missing"},
      "image_observation": {
        "bbox_xyxy_px": [840.2, 633.5, 902.3, 721.6],
        "contact_point_px": [871.25, 721.6],
        "confidence": 0.88,
        "occlusion": "partial",
        "origin": "observed",
        "detection_id": "f00120_d17"
      },
      "world_state": {
        "position_m": [21.96, -10.38, 0.0],
        "velocity_mps": [1.2, -0.3, 0.0],
        "heading_rad": 1.81,
        "position_covariance_m2": null,
        "origin": "inferred",
        "validity": "valid"
      },
      "visibility": "visible",
      "provenance": {"tracker": "identity_aware_tracker", "source_frame_indices": [120]}
    }
  ],
  "ball": {
    "entity_id": "ball:match",
    "image_observation": null,
    "world_state": {
      "position_m": [5.1, 2.0, null],
      "velocity_mps": [4.2, 0.8, null],
      "heading_rad": 0.19,
      "origin": "inferred",
      "validity": "height_unobservable"
    },
    "visibility": "occluded",
    "confidence": 0.42,
    "provenance": {"prediction_age_frames": 2, "source_frame_indices": [118]}
  },
  "missing_entities": [
    {"entity_id": "player:away:7", "reason": "outside_view", "last_observed_frame": 94}
  ],
  "attacking_direction": {"home": "+x", "away": "-x"},
  "frame_provenance": {"artifact_sha256": "...", "processing_time_ms": 31.4}
}
```

## Required enums

- `origin`: `observed`, `inferred`, `simulated`, `manual`, `missing`.
- `visibility`: `visible`, `partial`, `occluded`, `outside_view`, `unknown`.
- camera `state`: `detected`, `tracked`, `held`, `reused`, `reacquired`, `searching`, `unavailable`.
- `validity`: `valid`, `uncertain`, `off_pitch`, `unobservable`, `height_unobservable`, `invalid`.
- `identity_state`: `confirmed`, `candidate`, `track_only`, `unknown`.

An observed image box may lead to an inferred world position; these origins must be stored separately. A counterfactual or VR-generated entity must use `simulated` and must never overwrite the observed/inferred record.

## Uncertainty rules

Confidence is a scalar ranking score with a named producer; uncertainty is a calibrated error representation. Do not populate covariance or error quantiles with heuristics. Use `null` until calibration against held-out annotations exists. Preserve raw self-fit residuals under diagnostics, not as world-position uncertainty.

## Missing and occluded entities

Do not fabricate coordinates for an unobserved entity. A tracker prediction may be emitted with `origin: inferred`, a prediction age, reduced confidence, and explicit visibility. Once the finite prediction horizon expires, place the entity in `missing_entities` and omit world coordinates.

## Engine integration

- Convert meters to engine units in a thin adapter; retain the canonical right-handed frame in storage.
- Use `timestamp_ms`, not render-frame cadence, for interpolation.
- Start a new camera `epoch_id` after cuts, resolution/crop changes, or fixed-camera recalibration.
- Unity/Unreal interpolation may create transient render states, but those are `simulated` presentation states and are not written back as observations.

## Compatibility with current code

Current `GameStateFrame`, `EntityState`, `BallState`, `CameraParameters`, and provenance fields map into this contract, but a migration adapter is required. V1 adds source/camera mode, coordinate-system identity, full optional camera parameters, explicit uncertainty, observation origin, missing-entity records, stable engine-facing IDs, and schema-level separation of observed/inferred/simulated data.
