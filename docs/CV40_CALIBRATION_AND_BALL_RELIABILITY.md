# RE:PLAY CV 4.0 — Calibration and Ball Reliability

## Calibration

Reusable baselines and experiments include OpenCV/Hough lines, semantic YOLO pitch landmarks, robust hybrid homography estimation, independent structural checks, camera-cut boundaries, temporal feature tracks, measurement gating, and explicit calibration status/uncertainty. Do not promote a backend based on structural validity or smooth projections alone. Do not interpolate a homography across a cut.

Existing calibration artifacts include baseline comparisons and temporal cut/reacquisition diagnostics for the three local sources. Independent, dense image-to-pitch point labels are not available across the source videos, so verified meter error and held-out cross-camera accuracy remain **unavailable**.

## Ball

The repository has original and experimental ball trackers plus a reliability pipeline that distinguishes observed, inferred, unknown, and rejected false-positive states. Existing Phase CV reliability audit artifacts contain human-review queues, decisions, unresolved cases, and a selected-sample comparison. The defaults must not be replaced unless the reviewed sample and additional held-out clips support the change.

Ball precision/recall across matches, cut reacquisition accuracy, and false-positive rates on penalty/centre markings remain **unavailable** unless the labels cover those conditions. Proximity to a marking is not an absolute rejection rule; UNKNOWN must remain available. Ball proximity is not possession.
