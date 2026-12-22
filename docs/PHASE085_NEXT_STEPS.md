# Phase 0.85 Next Steps

1. Have a human independently annotate frames 0 and 110 with suggestions hidden, then validate the records. This is the immediate blocker for real accuracy measurement.
2. Review the remaining pilot suggestions in the existing assisted workflow, keeping decisions separate from independent labels.
3. Add legitimate line entities—detected line equations, vanishing points and known pitch-line incidence—rather than manufacturing point correspondences. This is the most promising path for collinear frame 110.
4. Investigate uncertainty-weighted joint optimization over semantic point residuals and explicit line-to-line residuals. Keep a held-out image feature set for candidate selection so refinement and validation do not reuse identical pixels.
5. Calibrate all thresholds against validated annotations; current gates are transparent engineering safeguards, not statistically calibrated probabilities.
6. Confirm source pitch dimensions before reporting metre errors.
7. After independent labels exist, run video-level testing using the exported observation records: keyframe calibration, physically meaningful camera-state estimation where supported, motion detection, periodic recalibration and hard reset at confirmed cuts.
8. Preserve AI-only, line-only, hybrid and controlled-selection ablations in temporal experiments.
9. Resolve AGPL deployment implications and run a genuine RTX 3050 CUDA/VRAM test in a separate environment.

The code is ready for a limited video-level temporal experiment as an observation source, but the calibration system is not ready for production adoption or accuracy claims.

