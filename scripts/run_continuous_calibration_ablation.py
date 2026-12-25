"""Run the existing TemporalPitchTracker with and without line refinement."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from replay.calibration.temporal_pitch_tracker import TemporalPitchTracker

VIDEOS=("sample_match","known_true_replay","broadcast_replay_test")
OUT=ROOT/"outputs"/"validation"/"continuous_calibration_ablation_20261017"
def jsonify(value):
 if isinstance(value,np.ndarray): return value.tolist()
 if isinstance(value,np.generic): return value.item()
 if isinstance(value,dict): return {str(k):jsonify(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)): return [jsonify(v) for v in value]
 return value
def main():
 OUT.mkdir(parents=True,exist_ok=True); summary={}
 for video in VIDEOS:
  source=ROOT/"data"/"test"/(video+".mp4"); summary[video]={}
  for name,interval in (("hough_refinement_enabled",8),("hough_refinement_disabled",0)):
   start=time.perf_counter(); rows=TemporalPitchTracker().calibrate_video_sequence(source,model_path=str(ROOT/"models"/"calibration"/"yolo_pitch_detection.pt"),refine_interval=interval); elapsed=time.perf_counter()-start
   payload={"video":video,"mode":name,"refine_interval":interval,"elapsed_seconds":elapsed,"frames":jsonify(rows)}
   path=OUT/video;path.mkdir(parents=True,exist_ok=True);(path/(name+".json")).write_text(json.dumps(payload,indent=2),encoding="utf-8")
   valid=sum(bool(x.get("valid")) for x in rows.values()); sources={}
   for x in rows.values(): sources[x.get("source","UNKNOWN")]=sources.get(x.get("source","UNKNOWN"),0)+1
   summary[video][name]={"frame_count":len(rows),"valid_frames":valid,"coverage":valid/max(1,len(rows)),"elapsed_seconds":elapsed,"sources":sources}
  (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
 print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
