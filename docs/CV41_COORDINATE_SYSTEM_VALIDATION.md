# CV 4.1 Coordinate-System Validation

`outputs/validation/cv41/coordinate_system_tests.json` records synthetic tests of identity, translation, scale, rotation, perspective, resized resolution, letterboxing, crop offsets, composed normalized-to-pixel mapping, inverse consistency, pixel-center preservation, and degenerate collinear landmarks. All 11 tests pass at numeric tolerances listed in the artifact.

The contract inspected is image `(u,v,1)` to canonical pitch `(X,Y,1)` in meters, with `H_p2i` the inverse direction. `GameStateReconstructor.load_calibration_index` parses the stored direction labels and normalizes interpolated matrices. Current sample source timestamps align to CFR `round(frame_id × 1000 / 25)`; all 750 game-state rows retain monotonically increasing 40 ms steps.

These are implementation tests only. They do not validate landmark correspondence, nominal pitch dimensions, lens distortion, pixel-scale drift, or world-coordinate accuracy in a real match. No claim of real-world spatial accuracy is made.
