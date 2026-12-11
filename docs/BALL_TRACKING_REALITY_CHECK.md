# RE:PLAY — Ball Tracking Reality Check

## Outcome

The earlier 100% ball availability was an operational coverage result, not an accuracy result. In the 250-frame scenario, the experimental pass converted the original 32 missing frames into 31 detector-backed observations and one one-frame inference. Its prior five-frame inference horizon also covered every other detector gap. No independent labels supported those substitutions.

The revised experimental export is deliberately less complete: **235 observed, 12 inferred, 3 unknown**. Frames **124, 241, and 242** are now `UNKNOWN`; their 3D ball is `null`, so the viewer does not invent a location after the 120 ms inference horizon. Production detection, tracking, calibration, and defaults were not changed.

## Source receipt and scope

| Source | Role |
|---|---|
| `data/test/sample_match.mp4` | 750-frame, 25 fps source footage |
| `outputs/validation/phase3d12/experimental_corrected_scenario.json` | original 250-frame 3D scenario |
| `outputs/sample_match/detections/detections.jsonl` | detector candidates and image boxes |
| `outputs/sample_match/ball_reliability/raw_ball_candidates.jsonl` | full-source candidate diagnostics |
| `outputs/sample_match/ball_reliability/validated_ball_track.jsonl` | full-source association states |
| `outputs/validation/cv_reliability/manual_review_queue.json` | existing 40-case unlabeled queue |

The generated review set is a **targeted diagnostic sample**, not a random evaluation sample. It cannot support overall recall, accuracy, or match-level precision.

## Temporal findings

- Original-missing frames 6–37 became a continuous candidate branch: 31 observed and one inferred. Detector confidence ranges from 0.2709 to 0.8051; maximum camera-compensated step speed is 8.46 m/s. This is plausible and smooth, but smoothness is not ground truth.
- The revised three-frame inference horizon leaves 12 inferred states and converts inference ages four and five to `UNKNOWN` at frames 124, 241, and 242.
- Seven alternatives remain explicitly rejected in the 10-second scenario. Four require implausible branch jumps; the three at frames 199, 203, and 218 are nearly coincident duplicate candidates and are retained for review.
- Candidate identity is association-based. Per-frame detection IDs do not prove persistent physical-ball identity, so reacquisition correctness remains unverified.

## Penalty-spot check

The full-source audit finds 12 candidates within 2.1 m of a canonical penalty spot at frames 600, 614, 627, 632, 661, 662, 665–668, 730, and 737. None are accepted by the audited full-source reliability output. The repeated pitch-space cluster, large branch jumps, lack of player support, and marking proximity make these strong **algorithmic marking suspects**.

They are not human-confirmed false positives. A real ball can be stationary on a penalty spot; the review clips therefore include both suspected marking cases and nearby reacquisition controls.

## Review package

`outputs/validation/ball_reality_check/run_001/` contains:

- 15 synchronized ±12-frame clips under `clips/`
- `review.html` with exactly three primary actions and optional corrected image coordinates
- `review_manifest.json`, with predictions and evidence
- `human_review_decisions.json`, stored separately and initially empty
- `temporal_audit.json`, `review_metrics.json`, `unresolved_cases.json`, and `recommendations.json`
- `visuals/review_cases_contact_sheet.jpg`
- versioned revised experimental artifacts under `experimental_pipeline/`

The 15 cases include five penalty-spot suspects, three reacquisition controls, two alternative-candidate cases, four inference/occlusion cases, and one apparently-correct routine observation. No prediction is pre-marked as verified.

## Human-review status and supported metrics

At delivery time, genuine human review is still pending: **0 of 15 cases are labelled**. Therefore:

- independently confirmed errors: **0 supplied**, not “no errors exist”;
- targeted accepted-observation precision: unavailable;
- false-negative count: unavailable;
- overall recall and accuracy: not reported.

After decisions are recorded, the review tool reports correct accepted observations, confirmed false positives, incorrect switches, corrected false negatives, unresolved cases, and precision only over reviewed detector-backed observations.

## 3D representation verification

- `OBSERVED` and bounded `INFERRED` samples contain coordinates and render normally.
- `UNKNOWN` frames contain `ball: null` plus `ball_reliability_state: "UNKNOWN"`; the Three.js mesh is hidden and the dashboard says `UNKNOWN`.
- Rejected alternatives remain in `rejected_ball_candidates` and can be shown as diagnostics, but they are never exported as an observed ball.
- This verifies state/schema/rendering behavior, not real-world localization accuracy.

## Ranked unresolved risks

1. **Independent correctness is unknown.** The detector-backed availability gain has no human reference labels.
2. **Reacquisition identity is unverified.** A plausible trajectory can still switch to a different white feature.
3. **Penalty markings remain detector attractors.** The current audit rejects them, but human confirmation and more matches are needed.
4. **Occlusion inference is model-only evidence.** Even three frames can be wrong during abrupt contact or deflection.
5. **Pitch coordinates inherit calibration error.** Camera compensation is only trustworthy where homography is reliable.
6. **Ground-plane export is not valid for airborne balls.** Height is not independently reconstructed.

## Final questions

1. **Why did availability reach 100%?** Thirty-one original missing frames received detector candidates, one received a short inference, and the five-frame inference policy filled all remaining gaps.
2. **Are penalty spots still accepted as balls?** None of the 12 audited near-penalty candidates is accepted. They remain algorithmic suspects pending human review.
3. **Are missing observations incorrectly filled?** The prior policy did force continuous availability through up to five inferred frames. The revised export marks frames 124, 241, and 242 `UNKNOWN`. The 31 detector substitutions still need human checking.
4. **Does ball identity remain consistent?** Not independently verified. Association continuity is plausible, but reacquisitions and alternative candidates can switch branches.
5. **How many errors were independently confirmed?** Zero labels have been supplied, so zero errors are independently confirmed so far.
6. **Which observations should become `UNKNOWN`?** Frames 124, 241, and 242 under the revised evidence horizon; human review may identify more.
7. **Does revised output improve the 3D replay?** It improves trustworthiness by removing unsupported coordinates. It intentionally reduces availability and does not prove better localization.
8. **Is the tracker ready for additional matches?** Yes for controlled experimental testing with review queues; no for production, tactical scoring, or VR training.

## Reproducible commands

```powershell
.\.venv\Scripts\python.exe scripts\run_cv_reliability_experiment.py `
  --output-dir outputs\validation\ball_reality_check\run_002\experimental_pipeline

.\.venv\Scripts\python.exe scripts\run_ball_reality_check.py `
  --experimental-dir outputs\validation\ball_reality_check\run_002\experimental_pipeline `
  --output-dir outputs\validation\ball_reality_check\run_002

.\.venv\Scripts\python.exe -m http.server 8765 `
  --directory outputs\validation\ball_reality_check\run_001
```

Open `http://127.0.0.1:8765/review.html`.

Record or summarize decisions from the command line:

```powershell
.\.venv\Scripts\python.exe scripts\ball_reality_review_tool.py `
  --manifest outputs\validation\ball_reality_check\run_001\review_manifest.json `
  --decisions outputs\validation\ball_reality_check\run_001\human_review_decisions.json `
  --metrics outputs\validation\ball_reality_check\run_001\review_metrics.json `
  --summary
```

Run validation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_cv_reliability.py tests\test_scenario_adapter.py tests\test_video_to_3d_validation.py -q
cd viewer\tactical-3d
npm run build
```
