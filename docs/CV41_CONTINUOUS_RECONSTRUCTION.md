# CV 4.1 Continuous Reconstruction Status

An 85-second, source-hash-matched `known_true_replay` scenario is now generated and materialized. It preserves all 2,125 source frames and source timestamps (0–84.96 s), 9 cut boundaries, and 10 broadcast segments. The game-state export passes validation against the existing `GameStateFrame` schema for all 2,125 rows.

Calibration is explicitly incomplete: 104 frames are direct estimates, 946 are bounded interpolations (successful 2 Hz anchors no more than 12 frames apart and within the same `TRACKABLE_LIVE` segment), and 1,075 frames are `UNAVAILABLE`. Overall accepted-calibration coverage is 49.41%; 512 frames belong to segments currently marked `UNKNOWN`, and another 563 frames have no accepted calibration. These CV40 scene/trackability labels remain unreviewed. No calibration or player positions are propagated across cuts or unknown segments; no player trajectory interpolation or synthetic frame was added.

The scenario includes 16,539 observed tracker samples and 2,009 tracker-inferred samples. Of all player samples, 12,211 have pitch coordinates while 6,337 remain without world coordinates. The 135 tracker IDs and team clusters are not verified physical identities. Ball states in the materialized timeline are 534 observed, 7 rejected, and 1,584 unknown; observed status is detector/tracker provenance, not independent correctness.

Materialization completed in approximately 1.03 seconds (9 chunks, 2,603 rows/s; peak process RSS about 72 MB), excluding upstream CV inference. This is an artifact-processing benchmark, not CV throughput or an accuracy result. Independent calibration/world-coordinate accuracy is unavailable because no human-labelled held-out landmark reference has been supplied. The 60-second timeline deliverable is met in duration, but not as a fully calibrated or independently validated reconstruction.

Machine-readable checks: `outputs/validation/cv41/known_true_replay_fullspan/scenario_validation.json`, `scenario_summary.json`, and `continuous_materialized/continuous_manifest.json`.
