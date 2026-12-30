# Calibration landmark and propagation diagnosis

The calibration model names 32 pitch landmark positions. Its [training dataset diagram](https://huggingface.co/datasets/martinjolif/football-pitch-detection/blob/main/pitch_keypoints.png) identifies labels 11 and 12 at the left penalty arc intersections, and 21 and 22 at the right penalty arc intersections. The [Roboflow coordinate configuration](https://github.com/roboflow/sports/blob/main/sports/configs/soccer.py) lists the model order as 01–13, 15–18, 20–32, 14, 19. The [training dataset configuration](https://huggingface.co/datasets/martinjolif/football-pitch-detection/blob/main/data/data.yaml) confirms the corresponding mirror pairs 10↔18 and 11↔19.

| Model tensor index, zero-based | Diagram label | Position in the RE:PLAY pitch |
| ---: | ---: | --- |
| 10 | 11 | Left penalty-area front, far arc intersection |
| 11 | 12 | Left penalty-area front, near arc intersection |
| 18 | 21 | Right penalty-area front, far arc intersection |
| 19 | 22 | Right penalty-area front, near arc intersection |

The worker used `±9.16 m`, the goal-area half-width, for the four transverse positions. A penalty arc is centered on the penalty spot. Its crossing with the penalty-area front is `16.5 - 11 = 5.5 m` from that center along the length axis. The transverse magnitude is therefore `sqrt(9.15² - 5.5²) = 7.31249 m`. The four fixed locations keep their existing length coordinates at `−36 m` and `+36 m`. The radius and offsets used here match the canonical RE:PLAY pitch dimensions.

## Cached physical remap and refit

This diagnostic reused the saved model keypoints, applied the fixed map to the four coordinates above, and reran the unchanged 0.50 confidence cut and 10 px RANSAC settings with the original temporal interpolation. It used no labels to refit. This is a diagnostic candidate rather than a result from the final repair path. Intermediate calibration artifacts are in `runs/diagnosis-refit/`.

| Clip | Baseline opposite-half anchors | Cached remap only | Baseline direct median / P90, m | Cached remap direct median / P90, m |
| --- | ---: | ---: | ---: | ---: |
| SNGS-021 | 1,725 | 2,001 | 7.47 / 67.58 | 7.17 / 68.39 |
| SNGS-030 | 3,202 | 2,716 | 11.59 / 84.68 | 8.02 / 91.10 |
| SNGS-042 | 3,423 | 3,465 | 2.97 / 92.95 | 3.36 / 92.80 |
| SNGS-080 | 912 | 676 | 6.52 / 77.54 | 7.44 / 77.92 |
| SNGS-094 | 0 | 4 | 5.10 / 8.47 | 4.96 / 8.14 |
| Total | 9,262 | 8,862 | | |

## Failures beyond the physical remap

Run the offline diagnostic from the repository root. It reads only the frozen pilot artifacts and writes a new results file.

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe benchmarks/calibration-repair-v1/diagnosis.py benchmarks/calibration-repair-v1/runs/diagnosis.json
```

The diagnostic evaluates an oracle on each labeled frame across identity, reflection about each axis, and rotation by 180 degrees. It uses the orientation with the smallest per-frame median residual. These are upper-bound diagnostic alternatives only. The `diagnosis.json` artifact records the per-mode counts, baseline errors, diagnostic errors and endpoint disagreements.

Large residuals appear at direct anchors before propagation. For example, at zero-based SNGS-080 frame 312 the worker accepted eight inliers with a 3.77 px mean fitted residual. Independent references gave 100.56 m median position error and 11 opposite-half anchors. The oracle rotation still left a 21.79 m median error. The independent raw reference homography fit from annotated box-bottom points placed the pixels reported as left penalty spot (tensor index 8) around `X=+41 m`, while the worker paired the same pixels with `X=-41.5 m`. The raw homography also kept the usual local axis derivative signs on that frame. A sign check alone would have accepted it.

The oracle selected different transforms for different clips and portions of clips. Most SNGS-021, SNGS-030, and SNGS-080 wrong-half cases benefited most from an X reflection. Fourteen SNGS-042 direct frames benefited most from a 180-degree rotation. SNGS-094 had zero baseline opposite-half anchors. Values still remained inaccurate after the label-assisted transform, indicating mismatch in the fit geometry in addition to ambiguous orientation. Adjacent direct endpoints changed oracle preference in spans that the baseline interpolated, including 87 scored intermediate frames on SNGS-080. This reinforces the need for independent geometric acceptance and temporal continuity checks.
