"""Render audit-only examples from the existing HOLD_LOCAL_T1 shadow records."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from replay.calibration.pitch_lock.semantic import FEATURES,project
OUT=Path('outputs/validation/stage_02_pitch_lock_candidate/hold_local_t1_shadow_095_115')
def line(im,p,color,label):
 p=np.rint(p).astype(int);cv2.line(im,tuple(p[0]),tuple(p[1]),color,3);cv2.putText(im,label,tuple(p.mean(0).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
def main():
 r=json.load(open(OUT/'hold_local_t1_shadow_metrics.json'));source=json.load(open('outputs/validation/stage_02_pitch_lock_candidate/physical_line_shadow_095_115/physical_line_shadow_metrics.json'));by={(x['frame'],x['track_id']):x for x in source};cap=cv2.VideoCapture('data/test/sample_match.mp4')
 for x,name in [(next(z for z in r if z['outcome']=='CLEAR_WORSENING'),'shadow_failure_frame_105.jpg'),(next(z for z in r if z['attempt'] and z['bound']==20 and abs(z['d'])>=19.99 and z['outcome']=='CLEAR_IMPROVEMENT'),'shadow_successful_20px_bound.jpg')]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,x['frame']);_,im=cap.read();row=by[(x['frame'],x['track_id'])];e=np.asarray(row['endpoints'],float);v=e[1]-e[0];n=np.array([-v[1],v[0]])/np.linalg.norm(v);H=np.asarray(x['H_operational']);Hs=np.asarray(x['H_shadow']);canonical=np.asarray(FEATURES[x['semantic_id']],float);q=project(H,canonical);qs=project(Hs,canonical);line(im,q,(0,0,255),'operational projected');line(im,qs,(255,0,255),'shadow projected');line(im,e+n*x['fit_offset'],(0,255,255),'FIT centerline');line(im,e+n*x['check_offset'],(0,255,0),'CHECK centerline');mid=e.mean(0);cv2.arrowedLine(im,tuple(mid.astype(int)),tuple((mid+50*n).astype(int)),(255,255,255),2);text=[f"frame {x['frame']} {x['track_id']} {x['semantic_id']}",f"d={x['d']:.2f}px bound={x['bound']:.0f}px fit offset={x['fit_offset']:.2f}px",f"CHECK pre={x['operational_check_error']:.2f}px post={x['shadow_check_error']:.2f}px uncertainty={x['check_uncertainty']:.2f}px",x['outcome']]
  for i,t in enumerate(text):cv2.putText(im,t,(20,35+i*30),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),3);cv2.putText(im,t,(20,35+i*30),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
  cv2.imwrite(str(OUT/name),im)
 cap.release()
if __name__=='__main__':main()
