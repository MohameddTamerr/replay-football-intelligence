"""Continuous full-frame diagnostic video rendering; does not alter calibration."""
from __future__ import annotations
import json, shutil, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from replay.calibration.temporal_pitch_tracker import extract_pitch_paint_diagnostics
from replay.calibration.visualizer import draw_pitch_overlay
from replay.schemas.calibration import CalibrationResult

OUT=ROOT/"outputs"/"visualizations"/"pitch_dip_fullframe_20261017"
VIDEOS=("sample_match","known_true_replay","broadcast_replay_test")

def tile(img,size):
 w,h=size; ih,iw=img.shape[:2]; s=min(w/iw,h/ih); a=cv2.resize(img,(round(iw*s),round(ih*s)),interpolation=cv2.INTER_AREA); c=np.zeros((h,w,3),np.uint8); x=(w-a.shape[1])//2;y=(h-a.shape[0])//2;c[y:y+a.shape[0],x:x+a.shape[1]]=a;return c
def label(img,title,detail):
 img=img.copy();cv2.rectangle(img,(0,0),(img.shape[1],48),(18,18,18),-1);cv2.putText(img,title,(9,21),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA);cv2.putText(img,detail,(9,42),cv2.FONT_HERSHEY_SIMPLEX,.36,(180,220,220),1,cv2.LINE_AA);return img
def h264(temp,final):
 ff=shutil.which("ffmpeg")
 if ff: subprocess.run([ff,"-y","-loglevel","error","-i",str(temp),"-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(final)],check=True);temp.unlink(missing_ok=True)
 else: temp.replace(final)
def render(video):
 source=ROOT/"data"/"test"/(video+".mp4"); cal=json.loads((ROOT/"outputs"/"validation"/"combined_best_pipeline"/video/"calibration.json").read_text()); samples={int(x["frame_id"]):x for x in cal["sample_homographies"]}
 out=OUT/video;out.mkdir(parents=True,exist_ok=True);cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS)or 25.;n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));size=(1280,720);four=cv2.VideoWriter_fourcc(*"mp4v")
 raw1=out/"full_video_comparison.raw.mp4";raw2=out/"full_video_dip_components.raw.mp4";w1=cv2.VideoWriter(str(raw1),four,fps,size);w2=cv2.VideoWriter(str(raw2),four,fps,(1278,720));stats={"frames":0,"calibration_available":0,"hough_segments":0,"near_turf_boundary_segments":0,"hough_midpoint_outside_turf":0}
 for fid in range(n):
  ok,frame=cap.read()
  if not ok: break
  d=extract_pitch_paint_diagnostics(frame); turf=d["turf_mask"];raw=d["raw_paint"];morph=d["morph_paint"];segs=d["hough_segments"]; seg_view=cv2.cvtColor(morph,cv2.COLOR_GRAY2BGR);count=0;boundary=cv2.distanceTransform(turf,cv2.DIST_L2,3)
  if segs is not None:
   for x1,y1,x2,y2 in segs[:,0]:
    cv2.line(seg_view,(x1,y1),(x2,y2),(0,0,255),2,cv2.LINE_AA);count+=1;mx,my=(x1+x2)//2,(y1+y2)//2;stats["near_turf_boundary_segments"]+=int(boundary[my,mx]<10);stats["hough_midpoint_outside_turf"]+=int(turf[my,mx]==0)
  stats["hough_segments"]+=count;stamp=f"F{fid:05d} | {fid/fps:.2f}s"
  if fid in samples:
   s=samples[fid];res=CalibrationResult(frame_id=fid,timestamp_ms=round(fid*1000/fps),backend=cal.get("backend","saved"),success=True,homography_pitch_to_image=s["homography_p2i"],homography_image_to_pitch=s["homography_i2p"],confidence=0.,correspondence_count=0,is_interpolated=False); final=draw_pitch_overlay(frame,res,line_color=(255,255,0));status="FRESH SAVED KEYFRAME | raw keypoints not retained | correspondences not retained";stats["calibration_available"]+=1
  else:
   final=frame.copy();cv2.rectangle(final,(0,final.shape[0]//2-34),(final.shape[1],final.shape[0]//2+34),(0,0,145),-1);cv2.putText(final,"CALIBRATION UNAVAILABLE: NO PER-FRAME RESULT STORED",(35,final.shape[0]//2+8),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA);status="UNAVAILABLE (not interpolated by visualizer)"
  orig=label(frame,"ORIGINAL",stamp);dip=label(seg_view,"DIP: HOUGH LINES",f"{stamp} | {count} segments | red = Hough");kp=label(frame,"YOLO KEYPOINTS",f"{stamp} | raw keypoints unavailable in saved artifact");fin=label(final,"FINAL CALIBRATION",status)
  w1.write(np.vstack((np.hstack((tile(orig,(640,360)),tile(dip,(640,360)))),np.hstack((tile(kp,(640,360)),tile(fin,(640,360)))))))
  t=cv2.cvtColor(turf,cv2.COLOR_GRAY2BGR);r=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR);m=cv2.cvtColor(morph,cv2.COLOR_GRAY2BGR)
  upper=np.hstack((tile(label(orig,"ORIGINAL",stamp),(426,360)),tile(label(t,"GREEN TURF MASK",stamp),(426,360)),tile(label(r,"WHITE LINE EXTRACTION",stamp),(426,360))))
  lower=np.hstack((tile(label(m,"MORPHOLOGICAL RESULT",stamp),(426,360)),tile(label(dip,"HOUGH LINE DETECTIONS",f"{count} segments"),(426,360)),tile(label(fin,"FINAL HOMOGRAPHY",status),(426,360))))
  w2.write(np.vstack((upper,lower)))
  stats["frames"]+=1
 cap.release();w1.release();w2.release();h264(raw1,out/"full_video_comparison.mp4");h264(raw2,out/"full_video_dip_components.mp4");stats["calibration_unavailable"]=stats["frames"]-stats["calibration_available"];stats["source_fps"]=fps;return stats
def main():
 OUT.mkdir(parents=True,exist_ok=True);summary={v:render(v) for v in VIDEOS};(OUT/"diagnostic_summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
