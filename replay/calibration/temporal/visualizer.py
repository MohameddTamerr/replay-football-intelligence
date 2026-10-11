"""Validation renderers for temporal calibration experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from replay.calibration.pitch_model import PitchModel
from replay.calibration.visualizer import draw_pitch_overlay
from replay.schemas.calibration import CalibrationResult
from .runner import ANCHORS, _project
from .schemas import TemporalCalibrationRecord


def _result(record: TemporalCalibrationRecord, backend: str = "temporal_candidate") -> CalibrationResult:
    return CalibrationResult(frame_id=record.frame_id, timestamp_ms=record.timestamp_ms, backend=backend,
        success=record.homography_pitch_to_image is not None, homography_pitch_to_image=record.homography_pitch_to_image,
        homography_image_to_pitch=record.homography_image_to_pitch, confidence=record.confidence,
        reprojection_error_px=record.reprojection_error_px, correspondence_count=record.correspondence_count,
        failure_reason="temporal_state_unknown" if record.homography_pitch_to_image is None else None)


def overlay_before_after(video_path: Path | str, baseline: dict[int, dict], candidate: Sequence[TemporalCalibrationRecord], output: Path | str) -> None:
    cap = cv2.VideoCapture(str(video_path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))
    last = None; model = PitchModel()
    for rec in candidate:
        ok, frame = cap.read()
        if not ok: break
        if rec.frame_id in baseline: last = baseline[rec.frame_id]
        if last:
            b = CalibrationResult(frame_id=rec.frame_id, timestamp_ms=rec.timestamp_ms, backend="FROZEN_STAGE2_HELD", success=True,
                homography_pitch_to_image=json.loads(last["homography_p2i_json"]), homography_image_to_pitch=json.loads(last["homography_i2p_json"]),
                confidence=float(last.get("confidence", 0)), reprojection_error_px=last.get("fitted_correspondence_residual_px"), correspondence_count=int(last.get("correspondence_count", 0)))
        else:
            b = CalibrationResult(frame_id=rec.frame_id, timestamp_ms=rec.timestamp_ms, backend="FROZEN_STAGE2_HELD", success=False, failure_reason="no_prior_detector")
        left = draw_pitch_overlay(frame, b, model)
        right = draw_pitch_overlay(frame, _result(rec), model)
        for img, title in ((left, "FROZEN BASELINE / SAMPLE-HOLD"), (right, f"CANDIDATE {rec.state} / {rec.source_type}")):
            cv2.rectangle(img, (0, 0), (min(670, w), 28), (20, 20, 20), -1)
            cv2.putText(img, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        writer.write(np.hstack([left, right]))
    cap.release(); writer.release()


def metrics(records: Sequence[TemporalCalibrationRecord]) -> dict:
    hs = [np.array(r.homography_pitch_to_image, float) if r.homography_pitch_to_image else None for r in records]
    center, anchor = [], []
    for a, b in zip(hs, hs[1:]):
        if a is None or b is None: continue
        da = np.linalg.norm(_project(a) - _project(b), axis=1)
        center.append(float(da[4])); anchor.append(float(np.median(da)))
    def stat(x): return {"median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x,95)), 3), "max": round(float(np.max(x)), 3)} if x else None
    rep = [r.reprojection_error_px for r in records if r.reprojection_error_px is not None]
    return {"projected_center_displacement_px": stat(center), "median_anchor_displacement_px": stat(anchor),
            "reprojection_error_px": {"median": round(float(np.median(rep)),3), "p95":round(float(np.percentile(rep,95)),3)} if rep else None}


def jitter_plot(baseline_records: Sequence[TemporalCalibrationRecord], candidate: Sequence[TemporalCalibrationRecord], output: Path | str) -> None:
    canvas=np.full((800,1400,3), 250, np.uint8)
    for idx,(name, records, color) in enumerate((("baseline",baseline_records,(30,80,220)), ("candidate",candidate,(40,150,40)))):
        vals=[]
        hs=[np.array(r.homography_pitch_to_image,float) if r.homography_pitch_to_image else None for r in records]
        for a,b in zip(hs,hs[1:]): vals.append(0.0 if a is None or b is None else float(np.median(np.linalg.norm(_project(a)-_project(b),axis=1))))
        base_y=360 if idx==0 else 700; scale=220/max(1.0,max(vals) if vals else 1)
        cv2.putText(canvas, name, (35,base_y-250), cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
        for x in range(1,len(vals)):
            p1=(int((x-1)*1350/max(1,len(vals)-1))+30, int(base_y-vals[x-1]*scale)); p2=(int(x*1350/max(1,len(vals)-1))+30,int(base_y-vals[x]*scale))
            cv2.line(canvas,p1,p2,color,1,cv2.LINE_AA)
        cv2.line(canvas,(30,base_y),(1380,base_y),(100,100,100),1)
    cv2.putText(canvas,"Median projected-anchor displacement per source frame (px)",(35,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
    cv2.imwrite(str(output),canvas)


def state_timeline(records: Sequence[TemporalCalibrationRecord], output: Path | str) -> None:
    colors={"SEARCHING":(0,165,255),"LOCKED":(0,180,0),"TRACKING":(0,180,0),"LOW_CONFIDENCE":(0,220,220),"HOLD":(180,100,0),"REACQUIRE":(0,80,255),"UNKNOWN":(80,80,80),"UPDATE_CANDIDATE":(180,0,180),"UNINITIALIZED":(80,80,80)}
    img=np.full((220,1400,3),245,np.uint8); n=max(1,len(records))
    for i,r in enumerate(records): cv2.rectangle(img,(int(i*1400/n),70),(int((i+1)*1400/n),145),colors.get(r.state,(0,0,0)),-1)
    cv2.putText(img,"Temporal calibration state timeline",(30,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
    cv2.putText(img,"GREEN=TRACKING/LOCKED  YELLOW=LOW_CONFIDENCE  BLUE=HOLD  RED=REACQUIRE  GRAY=UNKNOWN",(30,185),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
    cv2.imwrite(str(output),img)


def keypoint_track_video(video_path: Path | str, records: Sequence[TemporalCalibrationRecord], output: Path | str) -> None:
    cap=cv2.VideoCapture(str(video_path)); fps=cap.get(cv2.CAP_PROP_FPS) or 25.; w,h=int(cap.get(3)),int(cap.get(4)); wr=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    for r in records:
        ok,im=cap.read()
        if not ok: break
        if r.homography_pitch_to_image:
            pts=_project(np.array(r.homography_pitch_to_image,float))
            for x,y in pts:
                if 0<=x<w and 0<=y<h: cv2.circle(im,(round(x),round(y)),4,(0,255,0) if r.source_type!="UNKNOWN" else (0,0,255),-1)
        cv2.putText(im,f"{r.state} | {r.source_type} | tracks={r.tracked_feature_count} flow={r.optical_flow_agreement}",(15,32),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2,cv2.LINE_AA)
        wr.write(im)
    cap.release(); wr.release()


def cut_reacquisition_audit(video_path: Path | str, records: Sequence[TemporalCalibrationRecord], output: Path | str) -> None:
    """Render an auditable cut/reset/reacquisition timeline without bridging cuts."""
    cap=cv2.VideoCapture(str(video_path)); fps=cap.get(cv2.CAP_PROP_FPS) or 25.; w,h=int(cap.get(3)),int(cap.get(4)); wr=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    pending_cut=None
    for r in records:
        ok,im=cap.read()
        if not ok: break
        if r.cut_reset: pending_cut=r.frame_id
        if pending_cut is not None and r.source_type == "REACQUIRED":
            latency=r.frame_id-pending_cut; pending_cut=None
        else: latency=None
        label=("CUT → RESET → SEARCHING" if r.cut_reset else f"{r.state} | {r.source_type}")
        if latency is not None: label += f" | REACQUIRED IN {latency} FRAMES"
        cv2.rectangle(im,(0,0),(min(900,w),52),(10,10,10),-1)
        cv2.putText(im,label,(15,34),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,255) if r.cut_reset else (255,255,255),2,cv2.LINE_AA)
        wr.write(im)
    cap.release(); wr.release()
