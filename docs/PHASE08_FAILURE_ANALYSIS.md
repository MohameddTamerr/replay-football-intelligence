# Phase 0.8 Failure Analysis

## Pilot failures

- Frame 110: six model proposals became four exact correspondences after excluding `center_circle_left/right`; the backend correctly refused an under-redundant fit.
- Frame 340: eight proposals became six exact correspondences, but RANSAC retained only four (ratio 0.667). The backend correctly refused a homography with fewer than six inliers.
- Hybrid frames 110 and 340: no accepted semantic initialization existed, so refinement was not attempted.

The HSV/Hough baseline returned results for all five frames, but its median projected-line distance was 22.25–39.64 px. Those values indicate weak alignment evidence; they are not independent accuracy measurements.

## Known limitations

- Absolute left/right physical identity remains ambiguous without external orientation evidence. Vertical top/bottom ordering is checked; a vertically mirrored solution is rejected.
- The independent paint metric shares the same source image and can be contaminated by non-pitch white regions. It is cross-validation evidence, not ground truth.
- Unsupported extrapolation is limited by viewport/positive-depth checks, spatial coverage, and the canonical homography validator, but only sparse visible geometry is available in some views.
- Fixed canonical dimensions are source-unverified.
- No validated manual labels exist for these frames.
- GPU execution was actually probed and was unavailable in the isolated CPU-only environment.
- Temporal behavior, cut reacquisition and fixed-camera long-run stability were not measured in this independent-frame pilot.

## Safety behavior

There is no identity fallback, forced four-point acceptance, scalar confidence inflation, automatic annotation promotion, raw-matrix interpolation, or default production registration. Failures remain explicit in compatible `CalibrationResult` records and diagnostic images retain failure banners.

