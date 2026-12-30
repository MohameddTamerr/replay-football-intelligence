# Phase 2B independent calibration verification

**Locked promotion check failed.** The Phase 2A and Phase 2B paths remain opt-in. The original default is preserved.

## Root cause and repair

SNGS-027 mixed up both pitch ends and landmark identities. In frame 469, detector index 17 was assigned to the right penalty box at X = +36.0 m, while its pixel was at X = -52.30 m under an independent fit to the official labeled lines. The worker still returned seven inliers and a 3.44 px self-fit. Across 56 direct fits, 227 of 378 confident correspondences within 10 px of the fitted matrix were on the wrong half. All 28 direct fits retained by Phase 2A contained a wrong-half correspondence. [Audit and labeled overlays](audit_027.md)

Phase 2B scores candidate poses against independently extracted paint, directional line segments and visible junctions. It scores prior same-shot estimates with the same tests as raw candidates. Tied divergent fits and missing evidence produce UNKNOWN. Propagation is short and stays inside a verified registration chain. The verifier has no reference labels, clip-specific orientation rules or forced flips. Symmetric paint can still support the wrong absolute orientation when the hypothesis pool lacks a distinguishable alternative.

An initial development-only pass without the prior estimate scored 3.55% GS-HOTA at 24.95% calibration coverage. Phase 2A was added as a proposal before the locked clips were scored. First development pass (local artifact: `runs/comparison-pilot.json`) ? Frozen policy (local artifact: `runs/final-policy-lock.json`)

## Original five clips

| Pipeline | Calibration median / P90 | Wrong-half | Calibration coverage | Within 5 m, all eligible | Localization median / P90 | Localization coverage | Official GS-HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 5.62 / 80.38 m | 9,262 | 100.00% | 44.21% | 5.17 / 69.61 m | 80.76% | 3.82% |
| phase2a | 4.47 / 11.41 m | 4 | 99.96% | 55.89% | 4.54 / 11.35 m | 82.32% | 4.35% |
| phase2b | 3.15 / 77.18 m | 1,490 | 22.29% | 16.03% | 2.80 / 65.20 m | 18.03% | 1.64% |

Official GS-HOTA replays Stage 6 with identical cached detections, tracks and identity attributes. The Phase 2A score is from its controlled fixed-track replay. It uses the same conditions as Phase 2B.

## Three-way common reference errors

| Cohort | Common n | Baseline median / P90 | Phase 2A median / P90 | Phase 2B median / P90 |
| --- | ---: | ---: | ---: | ---: |
| Pilot calibration | 12,844 | 3.33 / 87.36 m | 2.67 / 5.87 m | 3.15 / 77.18 m |
| Pilot matched localization | 10,227 | 2.87 / 83.91 m | 2.40 / 5.85 m | 2.74 / 52.76 m |
| Locked calibration | 5,367 | 2.77 / 13.27 m | 2.76 / 7.27 m | 2.56 / 23.28 m |

Locked full-cohort within-5-metre success, with UNKNOWN counted as a miss, was 36.83% to 31.48% to 9.45%.

## Locked aggregate calibration

| Pipeline | Median / P90 | Wrong-half | Coverage | Within 5 m, all eligible |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 6.80 / 52.60 m | 3,260 | 100.00% | 36.83% |
| Phase 2A | 5.64 / 16.53 m | 40 | 71.37% | 31.48% |
| Phase 2B | 2.56 / 23.28 m | 88 | 12.55% | 9.45% |

The predeclared promotion gate required at least 95% coverage, improved full-cohort within-5-metre success, and no locked clip with more wrong-half projections than Phase 2A. Phase 2B failed all three conditions. SNGS-086 increased from zero to 88 wrong-half projections relative to Phase 2A.

## Per-clip calibration

Each cell shows median / P90, coverage, and wrong-half count.

| Clip | Baseline | Phase 2A | Phase 2B | Verification time |
| --- | --- | --- | --- | ---: |
| SNGS-021 | 7.74 / 68.57 m, 100.00%, 1,725 | 7.33 / 12.31 m, 100.00%, 0 | 6.05 / 8.20 m, 4.90%, 0 | 15.0 s |
| SNGS-030 | 10.87 / 84.33 m, 100.00%, 3,202 | 4.71 / 13.66 m, 100.00%, 0 | Unavailable, 0.00%, 0 | 13.6 s |
| SNGS-042 | 3.03 / 92.70 m, 100.00%, 3,423 | 2.40 / 4.86 m, 100.00%, 0 | 2.39 / 5.71 m, 66.85%, 0 | 15.4 s |
| SNGS-080 | 7.71 / 71.54 m, 100.00%, 912 | 5.20 / 13.34 m, 100.00%, 3 | 82.29 / 96.52 m, 28.93%, 1,490 | 14.8 s |
| SNGS-094 | 5.17 / 8.45 m, 100.00%, 0 | 5.20 / 8.89 m, 99.81%, 1 | 4.68 / 5.95 m, 3.22%, 0 | 17.8 s |
| SNGS-027 | 89.85 / 129.91 m, 100.00%, 6,743 | 109.19 / 122.10 m, 100.00%, 11,842 | Unavailable, 0.00%, 0 | 29.1 s |
| SNGS-025 | 9.54 / 102.81 m, 100.00%, 2,728 | Unavailable, 0.00%, 0 | Unavailable, 0.00%, 0 | 22.5 s |
| SNGS-050 | 8.92 / 21.70 m, 100.00%, 81 | 8.94 / 19.23 m, 100.00%, 40 | 1.96 / 5.26 m, 28.19%, 0 | 19.9 s |
| SNGS-086 | 4.77 / 18.01 m, 100.00%, 451 | 4.47 / 11.48 m, 100.00%, 0 | 27.72 / 71.25 m, 6.23%, 88 | 19.5 s |

GS-HOTA outside the five pilot clips is unavailable. The additional runs use only calibration artifacts. The locked clips are unseen intervals from matches represented in the pilot, so the check does not establish unseen-match performance.

## Failure examples and checks

- SNGS-027 frame 469 (local artifact: `runs/overlays/SNGS-027-audited-000469.jpg`). Phase 2B returns UNKNOWN. It abstained on all 63 sample frames, so the clip contributes zero calibration coverage and zero within-5-metre successes. The reduction in reported wrong-half counts on this clip reflects abstention.
- SNGS-080 frame 289 (local artifact: `runs/overlays/SNGS-080-accepted-000289.jpg`). Phase 2B accepted a poor whole-field projection despite local marking support. The four projected pitch-corner denominators have mixed signs, so this fit has a projective horizon through the pitch. The comparison highlights a distinct limitation beyond left/right symmetry. Whole-pitch geometric validity and orientation evidence should both be checked before enabling this verifier.
- SNGS-086 frame 85 (local artifact: `runs/overlays/SNGS-086-accepted-000085.jpg`). This locked clip retained only 6.23% coverage and still introduced wrong-half projections.
- Verified 6,750 source JPEG and presentation-time pairs, the frozen policy SHA, all nine candidate hashes, official TrackEval CSV parity for the five pilot clips, and 21 passing regression tests. Verification record (local artifact: `runs/verification.json`)

## Artifacts

[Results and per-clip official scores](results.json) ? Three-way overlays (local artifact: `runs/overlays/`) ? [Reproduction commands](README.md) ? Regression results (local artifact: `runs/final-tests.xml`)
