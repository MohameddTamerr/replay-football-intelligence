"""Generate additive Stage 2 temporal candidate artifacts; never writes frozen paths."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.calibration.temporal.runner import TemporalCalibrationRunner
from replay.calibration.temporal.schemas import TemporalCalibrationRecord
from replay.calibration.temporal.visualizer import overlay_before_after, metrics, jitter_plot, state_timeline, keypoint_track_video, cut_reacquisition_audit

OUT=ROOT/'outputs/validation/stage_02_temporal_candidate'

def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    video=ROOT/'data/test/sample_match.mp4'; artifact=ROOT/'outputs/validation/stage_02/calibration_learned_selected.json'
    runner=TemporalCalibrationRunner(); detector=runner.load_detector_records(artifact)
    cuts=runner.load_cut_frames(ROOT/'outputs/sample_match/broadcast/broadcast_segments.jsonl')
    saved=OUT/'temporal_calibration.json'
    if saved.exists():
        candidate=[TemporalCalibrationRecord(**r) for r in json.loads(saved.read_text(encoding='utf-8'))]
    else:
        candidate=runner.run(video,detector,cuts)
        saved.write_text(json.dumps([r.to_dict() for r in candidate],indent=2),encoding='utf-8')
    # Baseline is deliberately reconstructed as frozen sample-and-hold for fair comparison.
    baseline=[]; current=None
    for r in candidate:
        if r.frame_id in detector: current=detector[r.frame_id]
        H=json.loads(current['homography_p2i_json']) if current else None; I=json.loads(current['homography_i2p_json']) if current else None
        baseline.append(TemporalCalibrationRecord(r.frame_id,r.timestamp_ms,'DIRECT' if r.frame_id in detector else 'HOLD','DETECTOR_UPDATE' if r.frame_id in detector else 'HELD',float(current.get('confidence',0)) if current else 0,H,I,reprojection_error_px=current.get('fitted_correspondence_residual_px') if current else None))
    overlay_before_after(video,detector,candidate,OUT/'stage2_overlay_before_after.mp4')
    jitter_plot(baseline,candidate,OUT/'calibration_jitter_plot.png'); state_timeline(candidate,OUT/'calibration_state_timeline.png')
    keypoint_track_video(video,candidate,OUT/'calibration_keypoint_tracks.mp4')
    (OUT/'metrics.json').write_text(json.dumps({'baseline':metrics(baseline),'candidate':metrics(candidate),'status':'USER_VALIDATION_PENDING'},indent=2),encoding='utf-8')
    # Existing replay-transition footage validates reset semantics.  Sparse learned
    # measurements are intentionally requested only at shot starts/cuts.
    cut_video=ROOT/'data/test/known_true_replay.mp4'
    seg=ROOT/'outputs/validation/broadcast_transition_patch/known_true_replay_run/broadcast_segments.jsonl'
    if cut_video.exists() and seg.exists():
        from replay.calibration.backends.learned_pitch_calibrator import LearnedPitchCalibrator
        cut_frames=sorted(TemporalCalibrationRunner.load_cut_frames(seg))
        # SEARCHING probes independently through each post-cut shot.  This is
        # intentionally independent of pre-cut state and more aggressive than
        # normal TRACKING detector cadence.
        probe=sorted({0, *[f + d for f in cut_frames for d in range(0, 97, 12)]})
        learned=LearnedPitchCalibrator()
        raw=learned.calibrate_video_frames(cut_video, probe)
        detector_cut={r.frame_id:{'homography_p2i_json':r.homography_pitch_to_image,'correspondence_count':r.correspondence_count,'inlier_count':r.metadata.get('inlier_count',r.correspondence_count),'confidence':r.confidence,'reprojection_error_px':r.reprojection_error_px} for r in raw if r.success}
        cut_candidate=runner.run(cut_video,detector_cut,cut_frames)
        cut_reacquisition_audit(cut_video,cut_candidate,OUT/'calibration_cut_reacquisition_audit.mp4')
        latencies=[]; start=None
        for r in cut_candidate:
            if r.cut_reset: start=r.frame_id
            if start is not None and r.source_type=='REACQUIRED': latencies.append(r.frame_id-start); start=None
        (OUT/'cut_reacquisition_metrics.json').write_text(json.dumps({'cut_frames':cut_frames,'reacquisition_latency_frames':latencies},indent=2),encoding='utf-8')
if __name__=='__main__': main()
