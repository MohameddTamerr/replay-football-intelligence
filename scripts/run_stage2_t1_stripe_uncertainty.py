"""Four-frame, diagnostic-only painted-stripe uncertainty audit."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from replay.calibration.pitch_lock.registration import observe_pitch_lines
from replay.calibration.pitch_lock.semantic import FEATURES, associate, project
from replay.calibration.pitch_lock.centerline import measure_stripe_region, edge_to_center_bias, classify_change

FRAMES=(95,101,104,106)
def line(p,n,shape,color):
 p=np.asarray(p);n=np.asarray(n);t=np.array([-n[1],n[0]]);a=(p-1000*t).astype(int);b=(p+1000*t).astype(int);cv2.line(shape,tuple(a),tuple(b),color,2)
def main():
 out=Path('outputs/validation/stage_02_pitch_lock_candidate/t1_wired_095_115/stripe_uncertainty');out.mkdir(parents=True,exist_ok=True)
 rec={int(x['frame_id']):x for x in json.load(open('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json'))}
 ds={x['frame']:x['d'] for x in json.load(open('outputs/validation/stage_02_pitch_lock_candidate/t1_wired_095_115/metrics.json'))}
 cap=cv2.VideoCapture('data/test/sample_match.mp4');results=[]
 for f in FRAMES:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok, f
  _,mask,_=observe_pitch_lines(im);H=np.asarray(rec[f]['homography_pitch_to_image'],float);found,_=associate(H,mask);s=next(x for x in found if x.identity in FEATURES and FEATURES[x.identity] is not None)
  q=project(H,np.asarray(FEATURES[s.identity],float));t=(s.endpoints[1]-s.endpoints[0]);t=t/np.linalg.norm(t);n=np.array([-t[1],t[0]])
  # Entirely disjoint spatial halves: FIT is the early section and CHECK the late section.
  fit=measure_stripe_region(im,s.endpoints,np.arange(0,8));check=measure_stripe_region(im,s.endpoints,np.arange(8,16))
  obs=s.endpoints.mean(0)+check.get('center',0)*n;qmid=q.mean(0);signed=float((obs-qmid)@n);d=float(ds[f])
  # T1's residual convention is offset+d; the returned geometric correction is
  # therefore evaluated in that same convention without changing T1 itself.
  pred=abs(signed);ref=abs(signed+d);unc=check['uncertainty'];result=classify_change(pred,ref,unc)
  audit=im.copy();line(qmid,n,audit,(0,0,255));line(qmid-d*n,n,audit,(0,255,0));line(obs,n,audit,(255,255,0))
  for region,col in ((fit,(255,0,255)),(check,(0,255,255))):
   for r in region['records']:
    p=s.endpoints[0]+r['t']*(s.endpoints[1]-s.endpoints[0])
    cv2.circle(audit,tuple(np.rint(p).astype(int)),3,col,-1)
    if r['valid']:
     for z,c in ((r['edge_a'],(255,0,0)),(r['edge_b'],(0,0,255)),(r['center'],(255,255,255))):cv2.circle(audit,tuple(np.rint(p+z*n).astype(int)),3,c,-1)
  text=f'F{f} FIT {fit["state"]} CHECK {check["state"]} unc={unc:.2f}px pred={pred:.2f} ref={ref:.2f}'
  cv2.rectangle(audit,(0,0),(min(audit.shape[1],1500),65),(0,0,0),-1);cv2.putText(audit,text,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA);cv2.putText(audit,'red=pred green=refined cyan=CHECK centre; magenta=FIT cuts yellow=CHECK cuts',(12,52),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
  path=out/f'frame_{f:03d}_stripe_uncertainty.jpg';cv2.imwrite(str(path),audit)
  results.append({'frame':f,'fit':fit['summary'] if 'summary'in fit else None,'check':check['summary'] if 'summary'in check else None,'fit_valid_cross_sections':fit['valid_count'],'check_valid_cross_sections':check['valid_count'],'check_uncertainty':unc,'predicted_error':pred,'refined_error':ref,'result':result,'d':d,'edge_to_center_bias':edge_to_center_bias(check['width']),'clipping':'CONFIRMED' if f==101 and np.isfinite(unc) and ref>2*unc and np.sign(signed)==np.sign(signed+d) else 'NOT_CONFIRMED' if f==101 else None,'audit':str(path.resolve())})
 cap.release();(out/'metrics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
