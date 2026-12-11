# Phase 0.8 Calibration Comparison

## Verified pilot results

The five requested frames were independently decoded. Cached Phase 0.7 predictions avoided a second 140 MB model run. “Self-fit” below is RANSAC-inlier reprojection error, not ground truth accuracy.

| Frame | Proposed | Valid exact | Rejected semantic | AI inliers | AI result | Self-fit mean px | AI line median px | Hybrid line median px | HSV/Hough line median px |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 10 | 8 | 2 | 7 | success | 2.79 | 4.65 | 3.82 | 25.78 |
| 110 | 6 | 4 | 2 | — | fail | — | — | — | 22.25 |
| 185 | 11 | 9 | 2 | 8 | success | 3.24 | 8.22 | 7.51 | 28.59 |
| 340 | 8 | 6 | 2 | 4 | fail | — | — | — | 38.88 |
| 590 | 15 | 14 | 1 | 12 | success | 2.29 | 5.73 | 2.87 | 39.64 |

Totals: 50 proposals, 41 exact valid correspondences, 9 excluded circle-apex observations. AI calibration succeeded on 3/5 frames (60%); baseline calibration returned a homography on 5/5. On the three jointly successful frames, the AI projection had substantially lower median distance to independently extracted white paint. The hybrid improved the line objective and median distance on all three accepted AI frames.

This comparison supports geometric alignment, not absolute calibration accuracy. The white mask is image-derived evidence independent of fitted semantic points, but it is not human ground truth and can contain advertising/player/threshold artifacts.

## Runtime and resources

- Phase 0.7 CPU detector: 14.220 s wall for five frames including load/warm-up; 2.844 s/frame amortized.
- Detector peak process-tree RSS: 1,195,749,376 bytes.
- Phase 0.8 solve/validation on successful frames: about 27–35 ms/frame, excluding cached inference.
- HSV/Hough baseline: about 77–100 ms/frame in this run.
- Hybrid refinement: about 78–90 ms/frame on accepted frames.
- Actual isolated-runtime probe: PyTorch `2.14.1+cpu`, `cuda_available=false`, device count 0. RTX 3050 execution and 4 GB VRAM safety are therefore unverified.

Keyframe inference plus caching is practical for experiments; running this YOLOv8x pose model on every frame is not justified by the measured CPU cost.

## Independent accuracy

Unavailable. The annotation artifact contains zero validated frames and five draft landmarks. No landmark error, ground-plane error, regional error, or metre accuracy is reported. The assumed 105 × 68 m pitch also prevents verified metric-scale claims.

Recommendation: **C — Develop Hybrid Calibration**. The two evidence sources are complementary, but this remains research-only until annotation coverage and failure handling improve.

