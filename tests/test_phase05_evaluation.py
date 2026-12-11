import json
from pathlib import Path

from replay.evaluation.phase05 import evaluate_benchmark


def test_phase05_empty_annotations_persist_unavailable_metrics(tmp_path):
    calibration=tmp_path/"calibration.json"
    calibration.write_text(json.dumps([{"frame_id":0,"success":True,"confidence":.8,
        "homography_pitch_to_image":[[10,0,100],[0,10,100],[0,0,1]],
        "homography_image_to_pitch":[[.1,0,-10],[0,.1,-10],[0,0,1]]}]),encoding="utf-8")
    manifest=tmp_path/"manifest.json"; manifest.write_text(json.dumps({"independent_quality_gate":{"status":"not_preregistered"},"sources":[{
        "source_id":"x","split":"development","video_path":str(tmp_path/"none.mp4"),"calibration_artifact":str(calibration),
        "pitch_dimensions":{"status":"assumed_unverified_for_source"}}]}),encoding="utf-8")
    annotations=tmp_path/"annotations.json"; annotations.write_text(json.dumps({"videos":[{"source_id":"x","frames":[]}]}),encoding="utf-8")
    result=evaluate_benchmark(manifest,annotations,tmp_path/"out")
    assert result["image_reprojection_error_px"]["status"]=="unavailable"
    assert result["coverage"]["total_evaluated_frames"]==0
    assert (tmp_path/"out"/"cut_detection_metrics.json").exists()


def test_phase05_computes_independent_image_error_but_gates_meter_error(tmp_path):
    calibration=tmp_path/"calibration.json"
    calibration.write_text(json.dumps([{"frame_id":0,"success":True,"confidence":.8,
        "homography_pitch_to_image":[[10,0,100],[0,10,100],[0,0,1]],
        "homography_image_to_pitch":[[.1,0,-10],[0,.1,-10],[0,0,1]]}]),encoding="utf-8")
    manifest=tmp_path/"manifest.json"; manifest.write_text(json.dumps({"independent_quality_gate":{"status":"not_preregistered"},"sources":[{
        "source_id":"x","split":"development","video_path":str(tmp_path/"none.mp4"),"calibration_artifact":str(calibration),
        "pitch_dimensions":{"status":"assumed_unverified_for_source"}}]}),encoding="utf-8")
    annotations=tmp_path/"annotations.json"; annotations.write_text(json.dumps({"videos":[{"source_id":"x","frames":[{
        "frame_id":0,"review":{"status":"validated"},"landmarks":[{"landmark_id":"center_spot","image_x":103,"image_y":104,"pitch_x":0,"pitch_y":0}]}]}]}),encoding="utf-8")
    result=evaluate_benchmark(manifest,annotations,tmp_path/"out")
    assert result["image_reprojection_error_px"]["summary"]["median"]==5.0
    assert result["ground_position_error_m"]["status"]=="unavailable"


def test_phase05_cut_metrics_use_only_validated_review_ranges(tmp_path):
    calibration=tmp_path/"calibration.json"; calibration.write_text("[]",encoding="utf-8")
    manifest=tmp_path/"manifest.json"; manifest.write_text(json.dumps({"independent_quality_gate":{"status":"not_preregistered"},"sources":[{
        "source_id":"x","split":"development","video_path":str(tmp_path/"none.mp4"),"calibration_artifact":str(calibration),
        "detected_cut_frames":[10,30],"pitch_dimensions":{"status":"assumed_unverified_for_source"}}]}),encoding="utf-8")
    annotations=tmp_path/"annotations.json"; annotations.write_text(json.dumps({"videos":[{"source_id":"x","frames":[],
        "cut_review_ranges":[{"start_frame":0,"end_frame":40,"cut_frames":[10,20],"status":"validated"}]}]}),encoding="utf-8")
    evaluate_benchmark(manifest,annotations,tmp_path/"out")
    cuts=json.loads((tmp_path/"out"/"cut_detection_metrics.json").read_text(encoding="utf-8"))
    assert cuts["precision"]==0.5 and cuts["recall"]==0.5 and cuts["f1"]==0.5
