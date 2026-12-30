# SNGS-027 direct landmark audit

The frozen learned detector repeatedly assigned right-end landmark labels to pixels at the left end. Several mislabeled pixels also landed on different physical features. At one-based frame **469** (source index **468**), the worker reported seven inliers and a 3.44 px in-sample residual. Its direct homography had **136.57 m** median error against player foot anchors. An independent fit from six named field lines, with player anchors used only to verify the fit, had **0.27 m** median error.

| Zero-based model index | Worker intent | Assigned GSR (X, Y), m | Independent line fit (X, Y), m | Final worker pixel residual |
| ---: | --- | ---: | ---: | ---: |
| 17 | Right penalty-area top outer corner | (36.00, −20.16) | (−52.30, +18.93) | 2.33 px |
| 18 | Right penalty-area front inner point | (36.00, −9.16) | (−46.49, +20.18) | 4.04 px |
| 21 | Right penalty spot | (+41.50, 0.00) | (−42.19, +18.72) | 3.25 px |
| 24 | Right far corner | (+52.50, −34.00) | (−57.18, +12.12) | 3.15 px |
| 26 | Right goal-line/goal-area junction | (+52.50, −9.16) | (−45.11, +14.69) | 4.86 px |

The pixel labeled #17 is near the left goal line at the near penalty-area edge. The pixel labeled #21 is 18.72 m off the pitch centerline, so reflection of X alone would still leave a large error for a penalty-spot correspondence. The pixel labeled #24 lies beyond the left goal line according to the independent fit. These examples show both end-label errors and mismatched field features.

The independent named-line fit was identifiable and below a 3 m median on separate player-box reference anchors for all **56** successful direct frames. Of 587 confident landmark correspondences, 378 reprojected within 10 px under the final worker matrix. **227 of those 378** landed on the opposite half under the independent fit, with at least one such correspondence in **36 of 56** frames. Phase 2A retained 28 direct frames. All 28 contained such a wrong-end correspondence, accounting for **206 of the 220** close reprojections in those retained frames.

The 10 px diagnostic reconstructs agreement with the final homography. The original RANSAC membership mask is absent from the cached artifacts. The independent fit and all annotation-based error checks are for the audit only.

Marked landmark pixels (local artifact: `runs/audit-027-final/SNGS-027-000469-landmarks.jpg`) · Projected geometry versus labeled paint (local artifact: `runs/audit-027-final/SNGS-027-000469-lines.jpg`) · Machine-readable correspondence evidence (local artifact: `runs/audit-027-final/landmark_audit.json`)

Reproduce from the repository root.

```powershell
.\.venv\Scripts\python.exe benchmarks/calibration-verification-v1/audit_027.py --output benchmarks/calibration-verification-v1/runs/audit-027-repro
```
