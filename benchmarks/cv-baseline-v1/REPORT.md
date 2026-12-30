# RE:PLAY independent CV benchmark

**Pilot** measured on 5 SoccerNet GSR v1.3 validation clips.
Frozen RE:PLAY commit `bcc30b1adcbe461ec5e3600036bd78cb676a6fbf`. Official TrackEval commit `9c25232f6f2b56c9f203f1eb55784ff1e97df683`.

The benchmark ran Stage 2–6 using unchanged weights, thresholds, and defaults. See [protocol and exact commands](README.md) for the split, definitions, and training-provenance limits.

## Detection, tracking, and game state

| Clip | mAP50–95 | mAP50 | P50 | R50 | HOTA | DetA | AssA | IDF1 | ID switches | GS-HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 19.06% | 36.36% | 74.87% | 73.14% | 23.11% | 46.92% | 11.48% | 22.37% | 3605 | 3.82% |
| SNGS-021 | 29.19% | 51.62% | 82.39% | 78.86% | 26.55% | 52.96% | 13.40% | 24.75% | 592 | 1.93% |
| SNGS-030 | 14.87% | 30.98% | 78.51% | 55.18% | 20.60% | 37.22% | 11.53% | 23.82% | 592 | 2.47% |
| SNGS-042 | 19.07% | 35.23% | 69.85% | 76.52% | 23.92% | 47.59% | 12.16% | 22.92% | 781 | 6.39% |
| SNGS-080 | 11.95% | 24.51% | 66.05% | 67.31% | 18.25% | 43.73% | 7.67% | 15.92% | 703 | 0.58% |
| SNGS-094 | 21.71% | 40.62% | 79.27% | 83.82% | 23.46% | 50.10% | 11.06% | 22.69% | 937 | 3.01% |

TrackEval used 3,526 frames with person, camera, and pitch labels. Detection and 2D attribute checks used 3,750 person-labeled frames. See each clip in the JSON for its cohort.

## Calibration and localization

| Clip | Calibration median / P90 | Calibration valid coverage | Localization median / P90 | Localization valid coverage |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 5.62 / 80.38 m | 100.00% (57,625/57,625) | 5.17 / 69.61 m | 80.76% (46,536/57,625) |
| SNGS-021 | 7.74 / 68.57 m | 100.00% (11,894/11,894) | 7.53 / 61.34 m | 84.29% (10,026/11,894) |
| SNGS-030 | 10.87 / 84.33 m | 100.00% (10,674/10,674) | 5.40 / 75.21 m | 56.86% (6,069/10,674) |
| SNGS-042 | 3.03 / 92.70 m | 100.00% (14,317/14,317) | 2.65 / 91.33 m | 84.26% (12,064/14,317) |
| SNGS-080 | 7.71 / 71.54 m | 100.00% (7,868/7,868) | 7.39 / 51.39 m | 83.10% (6,538/7,868) |
| SNGS-094 | 5.17 / 8.45 m | 100.00% (12,872/12,872) | 5.10 / 8.25 m | 91.97% (11,839/12,872) |

Verified 3,750 JPEG packet hashes and presentation timestamps across the scored clips. The documented axis conversion gives 5.62 m median calibration error. The same calculation without the Y conversion gives 24.09 m. The conversion is fixed by the two pitch definitions.

## Identity attributes

| Attribute | Labeled | Box-matched | Unknown on matches | Correct | Accuracy on matches | End-to-end accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Role | 60,392 | 48,513 | 0 (0.00%) | 45,048 | 92.86% | 74.59% |
| Team | 56,102 | 44,952 | 10,012 (22.27%) | 32,338 | 71.94% | 57.64% |
| Jersey | 43,804 | 34,700 | 33,303 (95.97%) | 753 | 2.17% | 1.72% |

## Timing and memory

| Clip | Detect s | Calibrate s | Track s | Identity s | Game state s | Total s | Peak device VRAM MiB | Peak tree RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SNGS-021 | 81.94 | 107.43 | 131.06 | 284.37 | 4.81 | 609.61 | 694.00 | 1407.17 |
| SNGS-030 | 77.37 | 108.67 | 115.32 | 257.88 | 3.24 | 562.49 | 638.00 | 1480.66 |
| SNGS-042 | 84.47 | 110.64 | 157.08 | 331.25 | 6.40 | 689.84 | 634.00 | 1502.25 |
| SNGS-080 | 129.67 | 118.93 | 102.33 | 351.42 | 4.98 | 707.34 | 575.00 | 1412.81 |
| SNGS-094 | 79.94 | 111.70 | 150.90 | 367.73 | 6.41 | 716.67 | 694.00 | 1536.37 |

Total sequential inference time was 54.8 minutes, excluding packaging and scoring.

## Downstream score diagnostics

- Position only **10.67%**
- Position plus role **10.34%**
- Position, role, and team **8.66%**
- Official **3.82%**
- GSR ball boxes have 10.40% AP50 and 17.97% recall at the frozen operating point on 3,823 labeled boxes.
- Stage 4 ball tracking has 21.87% IoU50 recall and 59.77% output coverage on frames with annotated ball boxes. These are supplemental 2D GSR diagnostics.

The machine-readable results contain per-clip GS-HOTA components, attribute unknowns, calibration modes, and runtime samples. Diagnostic box overlays and official metric CSVs are next to those results.

Action spotting mAP and metric 3D ball accuracy are unavailable on these labels.

## Checks

- Benchmark tests recorded 5 tests, 0 failures, 0 errors, and 0 skips.
- Related repository tests recorded 100 tests, 0 failures, 0 errors, and 0 skips.

## Which module to improve first

1. **Camera calibration.** Every eligible reference produced a finite projection, but 32,150 of 57,625 projections missed by more than 5 m. Of 38,183 reference anchors at least 20 m from midfield along X, 9,262 projected at least 20 m into the opposite half. Direct anchors already had an 82.06 m P90. Interpolated anchors had an 80.60 m P90. Prioritize resolving the goal-end ambiguity of direct estimates before changing temporal propagation. The highest-motion clip, SNGS-094, had an 8.45 m P90, so the motion proxy alone does not explain the large errors.
2. **Track association.** Image-space DetA was 46.92% and AssA was 11.48%, with 3,605 CLEAR ID switches. The official cohort contained 1,103 predicted tracks for 112 reference tracks across five clips. Audit continuity through occlusion and camera motion, including how inaccurate calibration interacts with the tracker's pitch gate. The pilot establishes the association deficit. It does not isolate each internal gating or ReID mechanism.
3. **Jersey evidence.** Adding the jersey requirement dropped the position, role, and team diagnostic from 8.66% to 3.82% official GS-HOTA. Jersey was unknown on 33,303 of 34,700 labeled box matches. The OCR worker returned text on 784 of 6,227 crops and 641 yielded normalized numbers. Begin with usable crop and evidence coverage before revisiting vote thresholds. The historical sample-specific OCR override activated zero times across these five clips. Team-side alignment also abstained on SNGS-021 because its predicted goalkeeper evidence could not resolve the anonymous clusters.

## Failure examples

- **SNGS-080, frame 312.** Eleven of twelve people matched in image space. One projected from the annotated right half to the predicted left half with a 114.0 m error. Broadcast boxes (local artifact: `runs/pilot-001/scores/pilot-001/SNGS-080/overlays/05-frame-000312.jpg`) · Matched pitch anchors (local artifact: `runs/pilot-001/scores/pilot-001/SNGS-080/overlays/05-frame-000312-pitch.png`)
- **SNGS-080, frame 313.** A direct calibration frame still had a 104.7 m maximum matched-position error. Matched pitch anchors (local artifact: `runs/pilot-001/scores/pilot-001/SNGS-080/overlays/06-frame-000313-pitch.png`)
- **SNGS-080, frame 719.** Raw detector boxes matched 1 of 13 labeled people at IoU 0.50. Stage 6 matched zero. Several predicted boxes cover partial bodies in this close view. Broadcast boxes (local artifact: `runs/pilot-001/scores/pilot-001/SNGS-080/overlays/01-frame-000719.jpg`)

## Reproducibility and scope

- [Machine-readable scores](results.json), official GS-HOTA rows (local artifact: `runs/pilot-001/scores/pilot-001/gamestate/replay/person_detailed.csv`), official image tracking rows (local artifact: `runs/pilot-001/scores/pilot-001/tracking/replay/person_detailed.csv`), and frozen run manifest (local artifact: `runs/pilot-001/freeze.json`).
- All five clips completed without an out-of-memory failure. Identity consumed 26.5 minutes of the 54.8-minute inference total. This was a single sequential run with lightweight local scoring and checks during parts of it. Treat wall times as workstation measurements.
- The 59-clip validation split was deferred. Linear extrapolation from the pilot gives about 10.8 hours of sequential inference, plus dataset access and scoring time. The README gives the exact resumable `--full` commands. Only validation clips were acquired and scored.
- Existing ball-reliability integration tests regenerated two historical manifest timestamps during the first check. The original tracked contents were restored, and the reproduction instructions isolate those tests in a separate checkout.
