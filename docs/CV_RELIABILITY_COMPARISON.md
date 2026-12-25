# CV Reliability Comparison

## Deliverables

- Experimental engine-neutral scenario: `outputs/validation/cv_reliability/experimental_scenario.json`
- Frame-level ball audit: `outputs/validation/cv_reliability/ball_audit.json`
- Original/experimental counts: `outputs/validation/cv_reliability/comparison.json`
- Quality gates: `outputs/validation/cv_reliability/scenario_quality_gates.json`
- Forty-frame review queue: `outputs/validation/cv_reliability/manual_review_queue.json`
- Synchronized video: `outputs/validation/cv_reliability/ball_tracking_before_after.mp4`
- Review montage and identity comparison: `outputs/validation/cv_reliability/visuals/`

The Three.js viewer adds **CV reliability experiment** to the scenario selector. Rejected ball candidates appear as red dashed source boxes and red pitch rings. Observed, inferred, and missing states remain separate.

## Accuracy boundary

| Metric | Result |
|---|---|
| Ball precision | Unavailable — human queue pending |
| Ball recall | Unavailable — human queue pending |
| Ball localization error | Unavailable — no human pixel reference yet |
| Independently confirmed false positives | 0 supplied |
| Algorithmically rejected candidates, frames 0–249 | 7 |
| Full-source marking suspects from prior audit | 13 |
| Additional confirmed duplicate identities | 0 |
| Additional confirmed identity switches | 0 |

## Scenario gates

Playback remains available in diagnostic mode. Tactical decision assessment is blocked when the focal identity is unresolved, an essential ball state is missing/rejected, critical players are unverified, or calibration lacks independent support. The included scenario is therefore **not marked suitable for tactical decision scoring or VR training**.

## Final answers

1. **Why is the penalty spot detected as the ball?** It presents a small round high-contrast football-like image feature; production association lacks a pitch-marking model, and camera motion makes a static marking move in image space.
2. **Which false positives were independently confirmed?** None. The 40-frame independent review queue is unlabeled. Frames 600, 627, 632, 661, 662, 666, 668, and 737 are strong algorithmic suspects only.
3. **How many false ball observations were removed?** Seven alternative candidates are rejected in the 10-second experiment; none may yet be called human-confirmed false observations. The full-source predecessor rejected 24 candidates.
4. **Were legitimate ball observations lost?** Unknown without labels. The 10-second experiment increases selected detector-backed frames from 204 to 235, but that does not establish correctness.
5. **How are occlusions handled?** Up to five explicitly inferred frames, followed by missing; no inference is relabeled observed.
6. **Has continuity improved?** Operational availability rises from 87.2% to 100% for this clip. Accuracy improvement is unproven.
7. **Were additional duplicate players confirmed?** No.
8. **Did reconciliation introduce incorrect merges?** No incorrect merge is observed by consistency tests, but only pair 31/32 is merged and no independent identity ground truth exists.
9. **Are player positions and ball states correctly represented in 3D?** Schema/state mapping and viewer rendering are verified. Real-world positional correctness remains unverified.
10. **What prevents reliable tactical training?** Missing independent ball/identity labels, uncertain airborne-ball geometry, unmeasured calibration error, unresolved identities, incomplete association lineage, and unverified critical-player observations.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_cv_reliability_experiment.py
.\.venv\Scripts\python.exe -m pytest tests\test_cv_reliability.py -q

cd viewer\tactical-3d
npm run dev -- --port 4173
```

## Verification record

- Full repository suite: **751 passed**; 450 existing NumPy deprecation warnings and the existing invalid-media fixture warning.
- Focused ball, tracking, identity, scenario, and video-validation set: **64 passed**.
- Viewer production build: **passed** with Vite 7.3.7; existing bundle-size notice only.
- Live browser validation: scenario switch, frame synchronization, state readout, rejected-count integration, and original/experimental rendering passed; no console warnings or errors.
- Generated comparison video: MPEG-4, 1920×540, 25 fps, 250 frames, 10.0 seconds.
