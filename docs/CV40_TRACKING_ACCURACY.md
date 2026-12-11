# RE:PLAY CV 4.0 — Tracking Accuracy Baseline

The current tracker stack is reusable and includes multiple local tracking backends, OSNet appearance embeddings, team/kit descriptors, motion gating, camera-motion compensation, Kalman filtering, diagnostic events, and existing tracking comparison artifacts. Production configuration remains unchanged in this CV 4.0 increment.

For the 30-second, 1920×1080 sample, the persisted tracking run reports 750 frames, 192 tracker IDs, 17,685 detected human observations, 5,827 predicted human observations, 24.78% predicted observations, 13 short tracks under 15 frames, and 3 suspected abrupt-jump events. These are descriptive pipeline counts—not detection recall, HOTA, IDF1, switches, or verified identity accuracy. The run reports 96.47 tracker-stage FPS on its historical configuration; that is not a new RTX 3050 end-to-end benchmark.

For the 85-second 640×360 source, persisted detection metadata reports all 2,125 frames processed at 16.94 inference FPS on an RTX 3050 Laptop GPU, with 331.95 MB peak VRAM in that recorded run. Person detections appear in 64.99% of frames; ball detections in 34.92%. These are coverage diagnostics without box labels, and the 640×360 case used 1280 inference input. They do not establish detector recall or a resolution improvement.

Detection precision/recall, HOTA, IDF1, identity switches, fragmentation against ground truth, and cross-match generalization remain **unavailable** until a reviewed frame-level annotation set exists.
