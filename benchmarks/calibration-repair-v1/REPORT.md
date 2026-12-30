# RE:PLAY Phase 2A calibration root cause and repair

The calibration repair reduces opposite-half projections from **9,262 to 4** on the frozen five-clip pilot, while keeping **99.96%** of all 57,625 eligible anchors. Median error falls from **5.62 m to 4.47 m** and P90 from **80.38 m to 11.41 m**. This is an opt-in calibration timeline. Existing sparse calibration inputs retain their original behavior.

## What failed

The adapter passed eight asymmetric synthetic landmark checks, all 3,750 source JPEG hash and presentation timestamp checks, and 15 stage-timeline checks. The direct homography inverse round trips had a maximum error of 1.62e-11 px. RE:PLAY and SoccerNet share a 105 × 68 m, center-origin pitch. The adapter applies the documented Y-axis reflection and uses image-to-pitch matrices on bottom-center box anchors. Independent audit (local artifact: `runs/adapter-audit-001/adapter_audit.json`)

The wrong-end failures were already present in direct fits. In SNGS-080 at source frame 313 (zero-based index 312), the learned model labeled a visible right penalty-spot pixel as the left penalty spot. Its eight-inlier, 3.77 px self-fit assigned the wrong end. An independently fitted homography from the official semantic field lines placed human anchors at 0.15 m median error on that frame, compared with 100.56 m for the baseline direct matrix. The baseline also projected its left goal line onto the visible right end. Labeled line overlay (local artifact: `runs/adapter-audit-001/SNGS-080-000313-labelled-lines.jpg`) · Before/after pitch comparison (local artifact: `runs/comparison/SNGS-080-frame313-before-after.png`)

| Baseline mode | Opposite-half anchors | Eligible end-zone anchors | Median | P90 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 735 | 2,806 | 5.44 m | 82.06 m |
| Interpolated | 8,472 | 34,806 | 5.64 m | 80.60 m |
| Held | 55 | 571 | 5.08 m | 12.87 m |

Temporal interpolation spread low-residual, wrong-end fits to neighboring frames. A GT-assisted oracle flip reduced the tail but left material calibration error, and the preferred flip varied across clips. A separate four-point penalty-arc geometry refit reduced wrong-end cases to 8,862, with mixed per-clip effects. The repair keeps the original learned keypoint outputs and uses label-free image registration to reconcile the poses. [Detailed correspondence and oracle diagnosis](diagnosis.md)

## Repair

The candidate uses the existing learned observations and video-only image motion to compare pitches inside each shot. Consistent nearby fits are kept. A conflicting fit can be replaced by a consensus-supported direct anchor transported through the observed camera motion, up to ten seconds away. In the frame 313 example, the repair carries the accepted matrix from frame 349, 1.44 seconds later, and lowers the worst error on the same anchors from 117.2 m to 6.4 m. At ambiguous cluster ties, unsupported sources, and unregistered boundaries, unresolved frames stay unavailable. The explicit timeline prevents the tracker and game-state reconstructor from interpolating across missing frames or borrowing a matrix from the other side of a cut. The reconstructor also resets its spatial smoothing when the calibration chain changes. All thresholds are isolated to the opt-in repair.

## Pilot calibration results

| Clip | Median, before → after | P90, before → after | Candidate coverage | Candidate opposite-half |
| --- | ---: | ---: | ---: | ---: |
| SNGS-021 | 7.74 → 7.33 m | 68.57 → 12.31 m | 100.00% | 0 |
| SNGS-030 | 10.87 → 4.71 m | 84.33 → 13.66 m | 100.00% | 0 |
| SNGS-042 | 3.03 → 2.40 m | 92.70 → 4.86 m | 100.00% | 0 |
| SNGS-080 | 7.71 → 5.20 m | 71.54 → 13.34 m | 100.00% | 3 |
| SNGS-094 | 5.17 → 5.20 m | 8.45 → 8.89 m | 99.81% | 1 |
| **Pooled** | **5.62 → 4.47 m** | **80.38 → 11.41 m** | **99.96%** | **4** |

All 38,183 end-zone anchors stayed scored. The 24 newly unavailable anchors came from SNGS-094 and had 3.84 m baseline median error. None was a baseline wrong-half projection. On the 57,601 shared anchors, P90 changes from 80.40 m to 11.41 m. Full-cohort success within 5 m, counting unavailable as a miss, rises from 44.21% to 55.89%. Paired calibration results (local artifact: `runs/pilot-selective-paired.json`) · Remaining wrong-half anchors (local artifact: `runs/remaining-opposite-half.json`)

With tracks and jersey/team identities frozen, replaying Stage 6 raises official **GS-HOTA from 3.82% to 4.35%**. Localization P90 falls from 69.61 to 11.35 m and valid localization coverage increases from 80.76% to 82.32%. The evaluator's video-only team-side mapping still runs on the new game state. In SNGS-021 it resolves a previously unknown mapping and in SNGS-042 it reverses the estimated side assignment; clip-level GS-HOTA can therefore move differently from localization error. [Controlled Stage 6 replay](results.json)

The position-only diagnostic on the same frozen tracks rises from 10.67% to 11.67% with the official similarity function and attributes disabled. SNGS-042's team-disabled diagnostic improves from 6.39% to 6.58%, although its official fixed-track GS-HOTA falls from 6.39% to 3.55%. Position-only official pass (local artifact: `runs/rerun-fixed-tracks/scores/position-only.json`) · Team-disabled diagnostic (local artifact: `runs/rerun-team-ablation/diagnostic.json`)

The four remaining wrong-half anchors all occur on transported poses. Three are in adjacent SNGS-080 frames using frame 156's direct fit (roughly 49.6 m error each). One is on SNGS-094 with a 41.7 m error and frame 480 as its direct source. The pilot leaves smaller alignment and motion-transport errors as well, especially during shot geometry changes with sparse semantic landmarks.

## Full downstream rerun

Tracking, identity, and game state were recomputed sequentially on all five pilot clips. The frozen videos, detections, and per-detection OSNet embeddings were reused after verifying their input lineage. The independently generated final calibration files match the matrices used by the rerun byte for byte.

| Clip | GS-HOTA baseline | Fixed-track replay | Full rerun | Full localization P90 | Full localization coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 3.82% | 4.35% | 5.26% | 11.35 m | 82.99% |
| SNGS-021 | 1.93% | 7.59% | 8.15% | 12.22 m | 88.41% |
| SNGS-030 | 2.47% | 3.32% | 3.22% | 14.57 m | 60.40% |
| SNGS-042 | 6.39% | 3.55% | 6.48% | 4.87 m | 85.04% |
| SNGS-080 | 0.58% | 0.65% | 0.77% | 13.41 m | 87.10% |
| SNGS-094 | 3.01% | 3.03% | 2.85% | 8.64 m | 91.94% |

Pooled image tracking HOTA increases from **23.11% to 27.95%** and IDF1 from **22.37% to 27.80%**. CLEAR switches fall from **3,605 to 2,667**. The detector score is identical to Phase 1. Pooled end-to-end localization median falls from 5.17 m to 4.54 m and coverage rises from 80.76% to 82.99%. SNGS-094's full-rerun GS-HOTA falls from 3.01% to 2.85% despite better image tracking.

[Full machine-readable results](full-rerun/results.json) · Official GS-HOTA rows (local artifact: `runs/rerun-full/scores/gamestate/replay/person_detailed.csv`) · Artifact and score verification (local artifact: `runs/verified-results.json`)

The benchmark evaluated the five frozen pilot clips, used two clips to diagnose the abstention regression, and checked the final policy on two fresh clips. The 59-clip run remains deferred.

## Regression checks

81 tests passed on the final code across the new orientation tests and existing calibration coordinate, tracking, and game-state tests. The new checks cover wrong-end rejection, ambiguity, shot boundaries, unavailable coordinates, and image registration direction. The exact commands and artifact paths are in [README.md](README.md).

## Coverage regression and its resolution

The first untouched check exposed an all-UNKNOWN result on SNGS-052. Both near-tied anchor groups were supported by more than 35 direct fits. Their disagreement was only 8.1–9.5 m when compared through image registration. The original tie rule confused moderate fit disagreement with a competing pitch orientation. The release requires substantial support and a geometric disagreement greater than the existing half-pitch-width bound before a near tie vetoes the shot. The wrong-end and truly ambiguous tie tests still pass. All five pilot candidate timelines are byte-identical after this change, so both pilot game-state reruns use the same matrices as the release. Pilot timeline verification (local artifact: `runs/release-producer-verification.json`)

After that refinement, SNGS-052 recovered all 13,825 reference anchors, retained zero opposite-half errors, and scored 7.19 m median / 11.66 m P90 versus 7.43 m / 11.92 m for its frozen baseline. SNGS-059 kept full coverage with 1.91 m median / 3.07 m P90 versus 1.90 m / 3.04 m. These clips are development evidence after the refinement. First untouched check (local artifact: `runs/holdout-paired.json`) · Recheck after repair (local artifact: `runs/release-known-holdout-paired.json`)

The six focused repair tests include the moderate-disagreement regression that reproduced false abstention.

## Fresh clip verification

The final policy was frozen before scoring SNGS-027 and SNGS-089. Both came from new time intervals in matches already represented in the pilot. Their combined 1,500 JPEG packet hashes and timestamps matched the source, and both runs used untouched CPU keypoint inference at the baseline cadence.

| Fresh clip | Median, before → after | P90, before → after | Coverage, before → after | Opposite-half, before → after |
| --- | ---: | ---: | ---: | ---: |
| SNGS-027 | 89.85 → 109.19 m | 129.91 → 122.10 m | 100% → 100% | 6,743 → 11,842 |
| SNGS-089 | 4.04 → 4.03 m | 6.54 → 6.53 m | 100% → 100% | 0 → 0 |
| **Pooled** | **6.69 → 12.44 m** | **117.18 → 118.31 m** | **100% → 100%** | **6,743 → 11,842** |

SNGS-027 exposes a different failure mode from the intermittent pilot failures. The consensus is internally consistent but based on the wrong field geometry. Its retained direct fit at one-based frame 469 has 136.57 m median error on player anchors, while an independent fit to the semantic pitch lines has 0.27 m. Image motion can transport a coherent fit but cannot establish that the original field assignment is correct. With the same complete coverage, the candidate increased the number of opposite-half projections. The candidate stays opt-in. These checks do not support making it the default. Fresh scores (local artifact: `runs/fresh-holdout-paired.json`) · Labeled-line failure (local artifact: `runs/comparison/SNGS-027-frame469-labelled-lines.jpg`)

A production-ready successor needs an independent validity check on direct field-line geometry or a trusted orientation anchor. When that evidence conflicts or is absent, retaining UNKNOWN is preferable to propagating a numerically coherent wrong pose. No parameters were adjusted after scoring the fresh pair.
