# Phase 0.8 Next Steps

1. Complete and independently adjudicate a manual landmark subset, including all five pilot frames, while keeping predictions hidden during labeling. This is the highest priority because it enables actual error measurement and threshold calibration.
2. Confirm source-specific pitch dimensions before reporting ground-plane error in metres.
3. Improve partial-view coverage: train/evaluate exact painted intersections, calibrate score thresholds per landmark, and investigate whether curve observations should be modeled as conics rather than point correspondences.
4. Develop the hybrid into a joint robust objective with semantic residuals and paint-distance residuals, retaining ablations for AI-only and line-only evidence.
5. Add explicit orientation evidence (team/goal metadata or adjudicated pitch direction) before resolving the 180-degree identity ambiguity.
6. Evaluate temporal operation separately: infer keyframes, track stable image features or camera parameters between them, detect motion/zoom, periodically re-detect, and reset at confirmed cuts. Do not interpolate homography entries.
7. Evaluate fixed cameras with calibration reuse and drift alarms; evaluate moving PTZ broadcasts with cut-aware reinitialization. The planar backend can support both frame types, but neither long-sequence claim is yet verified.
8. Create a CUDA-capable isolated environment without modifying the working CPU environment, then run a real RTX 3050 batch-size-1 memory/latency test. Reduce resolution or model size only after measuring accuracy impact.
9. Resolve AGPL-3.0 deployment implications before any product integration.

Adoption gate: retain the production backend; expose Phase 0.8 only by explicit experimental selection until independent landmark accuracy, failure coverage, temporal stability, licensing, and regression risk are measured.

