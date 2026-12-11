# Phase 0.85 Failure Analysis

## Frame 110

The four eligible observations are `halfway_top`, `center_circle_top`, `center_circle_bottom`, and `halfway_bottom`. They all lie on canonical X=0 and are collinear. This is a geometric failure, not merely a six-point policy rejection: they cannot determine a planar homography.

The existing candidate does not safely recover the frame. Its median semantic residual is 44.96 px, p90 is 173.14 px, and its semantic cross-check has zero pitch hull area. Its 22.25 px line median alone is insufficient evidence because the existing estimator and line diagnostic both depend on image-line observations.

Additional legitimate off-axis intersections or a separately supported camera/line model would be needed. The excluded centre-circle left/right apex labels were not reintroduced.

## Frame 340

Six exact observations are spatially non-degenerate, so the frame is mathematically solvable. RANSAC retained only four; `center_circle_top` and `halfway_bottom` were inconsistent with the supported subset. This is a robust-support failure rather than a simple minimum-input policy rejection.

The existing candidate also conflicts with semantics: median residual 138.21 px and p90 513.86 px. Its separate line median is 38.88 px, above the declared gate. Controlled fallback therefore rejects it.

## Other existing candidates

Existing homographies on frames 0, 185, and 590 were also rejected as fallbacks because semantic median/p90 discrepancies were large. Returning a matrix was correctly not treated as evidence of correctness.

No pilot fallback was selected, so fallback did not introduce incorrect geometry. This does not prove the fallback path is accurate; synthetic tests only establish selection logic and mathematical consistency.

