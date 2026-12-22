# RE:PLAY CV 4.0 — Broadcast Scene Understanding

## Current implementation

The existing production broadcast pipeline segments cuts and transitions, extracts sampled pitch/player/view features, proposes replay links, then applies a boundary state machine. CV 4.0 adds a separate experimental sidecar manifest; the hash-frozen production schema/runner remain unchanged. The sidecar adds two independent fields:

- `scene_category`: a fine scene vocabulary (`LIVE_WIDE_PLAY`, `LIVE_PARTIAL_PITCH`, `LIVE_CLOSE_UP`, `LIVE_DEAD_BALL`, `REPLAY`, `SLOW_MOTION_REPLAY`, cutaways, graphics, transitions, and `UNKNOWN`).
- `tracking_suitability`: `TRACKABLE_LIVE`, `PARTIALLY_TRACKABLE_LIVE`, `LIVE_BUT_UNTRACKABLE`, `NON_LIVE_REPLAY`, `NON_TACTICAL`, or `UNKNOWN`.

The old `segment_type` and `analysis_eligible` values are retained in the source records for compatibility. The sidecar adds source SHA-256 and a stable source ID. Source frame and timestamp boundaries are retained as detected; excluded time is not removed or concatenated.

## Evidence policy

The initial mapper is conservative. A prior live segment with a wide camera scale maps to `LIVE_WIDE_PLAY` / `TRACKABLE_LIVE`; a medium scale maps to `LIVE_PARTIAL_PITCH` / `PARTIALLY_TRACKABLE_LIVE`. A segment already labeled replay maps to `REPLAY` / `NON_LIVE_REPLAY`. Other legacy `NON_PLAY` and `UNKNOWN` labels remain fine-category `UNKNOWN` and suitability `UNKNOWN`, because green coverage and contour counts cannot reliably distinguish a live close-up from a crowd, coach, bench, ad, studio shot, or transition.

Dead-ball, celebration, slow-motion, and specific non-tactical categories are part of the schema but are **not yet predicted**. Replay playback speed is not independently established by the legacy replay result, so it is not labeled slow motion. `scene_review_status` remains `UNREVIEWED`; automated predictions never become human labels.

This is an additive experimental classification layer, not a claimed universal classifier. The established broadcast modules are hash-frozen by a repository regression test and remain unchanged. The layer does not change production detection/tracking/calibration defaults or modify source video.

## Validation

Tests verify axis separation, replay exclusion, preservation of original time boundaries, explicit uncertainty for ambiguous `NON_PLAY`, and schema vocabulary. These tests validate code semantics—not scene-category accuracy against humans.

Current independent scene metrics: **unavailable**. The existing long-video report has 46 cut boundaries and 47 coarse segments, but no adjudicated frame/segment scene labels. Correctly excluded non-tactical segments and false exclusions of live segments therefore cannot yet be counted.

### CV 4.0 smoke/feasibility runs (all unreviewed)

| Source | Cut/segment result | CV 4.0 sidecar result | Runtime / limitation |
|---|---|---|---|
| 30 s `sample_match` | 0 cuts / 1 segment | 1 `LIVE_WIDE_PLAY`, trackable | 8.3 s; replay embeddings mocked, no human scene labels. |
| 85 s `known_true_replay` | 9 cuts / 10 segments | 6 `LIVE_WIDE_PLAY`, 4 `UNKNOWN` | 4.0 s; replay embeddings mocked. UNKNOWN is not silently excluded. |
| 190.56 s `broadcast_replay_test` | 46 cuts / 47 segments | 22 `LIVE_WIDE_PLAY`, 1 `LIVE_PARTIAL_PITCH`, 24 `UNKNOWN` | 63.6 s for cuts/features. Replay matching explicitly skipped because the existing full matcher took about 4,863.6 s on this source. |

The 190.56-second run is **cut and coarse-feature coverage only**, not a complete scene classifier result: replay matching was not run and all labels remain `UNREVIEWED`. The `UNKNOWN` count is not evidence that all such spans are non-tactical.

### CV 4.0 smoke/feasibility runs (all unreviewed)

| Source | Cut/segment result | CV 4.0 sidecar result | Runtime / limitation |
|---|---|---|---|
| 30 s `sample_match` | 0 cuts / 1 segment | 1 `LIVE_WIDE_PLAY`, trackable | 8.3 s; replay embeddings mocked, no human scene labels. |
| 85 s `known_true_replay` | 9 cuts / 10 segments | 6 `LIVE_WIDE_PLAY`, 4 `UNKNOWN` | 4.0 s; replay embeddings mocked. UNKNOWN is not silently excluded. |
| 190.56 s `broadcast_replay_test` | 46 cuts / 47 segments | 22 `LIVE_WIDE_PLAY`, 1 `LIVE_PARTIAL_PITCH`, 24 `UNKNOWN` | 63.6 s for cuts/features. Replay matching explicitly skipped because the existing full matcher took about 4,863.6 s on this source. |

The 190.56-second run is **cut and coarse-feature coverage only**, not a complete scene classifier result: replay matching was not run and all labels remain `UNREVIEWED`. The `UNKNOWN` count is not evidence that all such spans are non-tactical.

## Next experiment

Prepare a small stratified human-reviewed set across the 30-second, 85-second, and 190.56-second sources. Include cutaways, live close-ups, wide and partial pitch, dead-ball, suspected replay/slow motion, celebrations, and ambiguous transitions. Keep a held-out source/match split. Only add automated predictors for categories with a defensible evidence source and measured precision/recall; default unsupported categories to `UNKNOWN`.
