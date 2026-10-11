"""Thin executable runner for the additive pitch-lock experiment."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from replay.calibration.pitch_lock import observe_pitch_lines,refine_homography
def main():
 p=argparse.ArgumentParser();p.add_argument('--video',default='data/test/sample_match.mp4');p.add_argument('--output',default='outputs/validation/stage_02_pitch_lock_candidate');p.add_argument('--start-frame',type=int,default=0);p.add_argument('--end-frame',type=int);a=p.parse_args();cap=cv2.VideoCapture(a.video)
 if not cap.isOpened():raise SystemExit('Cannot open video')
 fps=cap.get(5);n=int(cap.get(7));end=min(n-1,a.end_frame if a.end_frame is not None else n-1);out=Path(a.output);out.mkdir(parents=True,exist_ok=True); cap.set(1,a.start_frame);H=np.eye(3); rec=[]
 for f in range(a.start_frame,end+1):
  ok,im=cap.read();
  if not ok:break
  field,lines,dist=observe_pitch_lines(im); H2,accepted,pre,post=refine_homography(H,dist,field);H=H2 if accepted else H
  rec.append({'frame_id':f,'timestamp':f/fps,'output_type':'REFINED_UPDATE' if accepted else 'TRACKED_UPDATE','line_observation_called':True,'observed_line_pixel_count':int((lines>0).sum()),'refinement_attempted':True,'refinement_accepted':bool(accepted),'pre_refinement_check_error':pre,'post_refinement_check_error':post})
 (out/'pitch_lock_per_frame_metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in rec));(out/'pitch_lock_update_cadence.json').write_text(json.dumps({'source_fps':fps,'source_frame_count':len(rec),'REFINED_UPDATE':sum(x['refinement_accepted'] for x in rec),'TRACKED_UPDATE':sum(not x['refinement_accepted'] for x in rec),'line_observation_calls':len(rec),'refinement_calls':len(rec),'cadence_sum':len(rec)}));print(len(rec))
if __name__=='__main__':main()
