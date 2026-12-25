# Phase 0.85 Comparison

## Five-frame result

| Frame | Existing candidate | AI candidate | Refined hybrid | Controlled outcome | AI line median px | Hybrid line median px |
|---:|---|---|---|---|---:|---:|
| 0 | returned, rejected | accepted | accepted | AI-supported hybrid | 4.65 | 3.82 |
| 110 | returned, rejected | insufficient exact points | unavailable | no reliable calibration | — | — |
| 185 | returned, rejected | accepted | accepted | AI-supported hybrid | 8.22 | 7.51 |
| 340 | returned, rejected | insufficient RANSAC support | unavailable | no reliable calibration | — | — |
| 590 | returned, rejected | accepted | accepted | AI-supported hybrid | 5.73 | 2.87 |

Candidate availability and accepted coverage are deliberately different:

- Existing returned 5/5 candidates, but none passed the controlled fallback gates.
- AI returned accepted calibrations on 3/5.
- Hybrid was available and accepted on the same 3/5.
- Controlled coverage was 3/5: hybrid three times, fallback zero times, explicit rejection twice.

The line-refined candidate improved its optimization/cross-validation line median on all three supported frames. Semantic medians after refinement were 3.64, 7.65 and 6.67 px. These are not independent human-label errors.

The existing candidate’s semantic median residual was 44.96 px on frame 110 and 138.21 px on frame 340. Frame 340 also had a 38.88 px line median. These conflicts prevented unsafe fallback.

Selection takes roughly 30–92 ms/frame in this run, depending on candidate availability. This excludes cached YOLO inference. Phase 0.8 measured YOLO CPU inference at 2.844 s/frame including load/warm-up and peak process-tree RSS at 1,195,749,376 bytes. Phase 0.85 records selector process RSS endpoints but does not claim them as peak memory.

## Accuracy status

Independent reprojection accuracy remains unavailable: none of the five pilot frames is independently validated. The annotation file contains five draft landmarks on frame 613, outside this pilot, and zero validated frames. Ground-plane accuracy in metres is also unavailable because the 105 × 68 m source dimensions are unverified.

The experiment demonstrates safer candidate rejection and improved supported image-alignment diagnostics, not improved real-world coordinate accuracy.

