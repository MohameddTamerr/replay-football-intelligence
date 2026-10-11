"""Offline T1 bound sweep for frames 101, 104 and 106; no outputs are saved."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from replay.calibration.pitch_lock.registration import observe_pitch_lines
from replay.calibration.pitch_lock.semantic import FEATURES, associate, project
from replay.calibration.pitch_lock.centerline import measure_stripe_region
from replay.calibration.pitch_lock.t1 import refine_t1

def main():
 rec={int(x['frame_id']):x for x in json.load(open('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json'))}
 cap=cv2.VideoCapture('data/test/sample_match.mp4'); report={}
 for f in (101,104,106):
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
  _,mask,_=observe_pitch_lines(im);H=np.asarray(rec[f]['homography_pitch_to_image'],float);found,_=associate(H,mask);s=next(x for x in found if x.identity in FEATURES and FEATURES[x.identity] is not None)
  q=project(H,np.asarray(FEATURES[s.identity],float));t=s.endpoints[1]-s.endpoints[0];t=t/np.linalg.norm(t);n=np.array([-t[1],t[0]])
  fit=measure_stripe_region(im,s.endpoints,np.arange(0,8));check=measure_stripe_region(im,s.endpoints,np.arange(8,16))
  fit_offset=float((s.endpoints.mean(0)-q.mean(0))@n); check_offset=float(((s.endpoints.mean(0)+check.get('center',0)*n)-q.mean(0))@n)
  rows=[]
  for bound in (4,8,12,16,20,24,1000):
   r=refine_t1([],np.array([fit_offset]),q[0],q[1],bound_px=bound);d=r['d'];rows.append({'bound':'unconstrained' if bound==1000 else bound,'d':d,'fit_residual':r['post'],'check_error':abs(check_offset+d),'bound_hit':abs(abs(d)-bound)<1e-5 if bound!=1000 else False})
  report[str(f)]={'fit_offset':fit_offset,'check_offset':check_offset,'check_uncertainty':check['uncertainty'],'sweep':rows}
 cap.release();print(json.dumps(report,indent=2,allow_nan=True))
if __name__=='__main__':main()
