"""Execute semantic T1 pitch-lock corrections against temporal predictions."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from replay.calibration.pitch_lock.registration import observe_pitch_lines
from replay.calibration.pitch_lock.semantic import FEATURES, associate, project
from replay.calibration.pitch_lock.t1 import refine_t1
from replay.calibration.pitch_lock.t1_evidence import spatial_fit_check_evidence
from replay.calibration.pitch_lock.centerline import classify_change
from replay.calibration.pitch_lock.adaptive_bound import choose_adaptive_bound

def main():
 p=argparse.ArgumentParser();p.add_argument('--video',default='data/test/sample_match.mp4');p.add_argument('--output',default='outputs/validation/stage_02_pitch_lock_candidate/t1_wired_095_115');p.add_argument('--start',type=int,default=95);p.add_argument('--end',type=int,default=115);p.add_argument('--frames');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 rec={int(x['frame_id']):x for x in json.load(open('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json'))};cap=cv2.VideoCapture(a.video);fps=cap.get(cv2.CAP_PROP_FPS)or 25;vw=cv2.VideoWriter(str(out/'pitch_lock_t1_wired_095_115.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/2,(1280,720));rows=[];frames=[int(x) for x in a.frames.split(',')] if a.frames else list(range(a.start,a.end+1))
 for f in frames:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();field,mask,dist=observe_pitch_lines(im);raw=rec[f]['homography_pitch_to_image'];status='INSUFFICIENT_EVIDENCE';d=0.;app=False;accepted=False;H=None;e=None;r=None
  policy=None
  if raw:
   H=np.asarray(raw,float);found,_=associate(H,mask);ids=[s for s in found if s.identity in FEATURES and FEATURES[s.identity] is not None]
   if ids:
    app=True;s=ids[0];q=project(H,np.asarray(FEATURES[s.identity],float));e=spatial_fit_check_evidence(im,s.endpoints,q)
    if e is not None:
     # No CHECK value enters this policy or the optimizer.
     last=[x['frame_id'] for x in rec.values() if x['frame_id']<f and x.get('state')=='TRACKING' and x.get('confidence',0)>=.6]
     policy=choose_adaptive_bound(state=rec[f].get('state','UNKNOWN'),cut_reset=rec[f].get('cut_reset',False),temporal_uncertainty_px=rec[f].get('reprojection_error_px') or 0.,recent_motion_allowance_px=0.,semantic_confidence=s.confidence,fit_support=e['fit']['valid_count'],frames_since_last_lock=f-(max(last) if last else f))
     if policy['allowed']:
      n=e['normal'];r=refine_t1([],np.array([e['fit_offset']]),q[0],q[1],bound_px=policy['computed_bound_px']);d=r['d'];accepted=abs(d)<=policy['hard_max_px'] and r['post']<=r['pre'];status='ATTEMPTED_ACCEPTED' if accepted else 'ATTEMPTED_REJECTED'
      if accepted:H=np.array([[1,0,d*n[0]],[0,1,d*n[1]],[0,0,1.]])@H
     else:status='ADAPTIVE_BLOCKED_'+rec[f].get('state','UNKNOWN')
    else:status='INSUFFICIENT_FIT_EVIDENCE'
  view=im.copy();cv2.putText(view,f'F{f} {status} d={d:.2f}',(20,40),0,.8,(255,255,255),2);vw.write(cv2.resize(view,(1280,720)));row={'frame':f,'t1_applicable':app,'t1_called':app,'accepted':accepted,'status':status,'d':d}
  if e is not None:
   row.update({'measurement_source':e['measurement_source'],'fit_signed_offset':e['fit_offset'],'fit_residual_after':abs(e['fit_offset']+d) if r else None,'check_error_before':abs(e['check_offset']),'check_error_after':abs(e['check_offset']+d) if r else None,'check_uncertainty':e['check_uncertainty'],'check_result':classify_change(abs(e['check_offset']),abs(e['check_offset']+d),e['check_uncertainty']) if r else 'INSUFFICIENT','operational_T1_pixel_ids':len(e['operational_T1_pixel_ids']),'check_pixel_ids':len(e['check_pixel_ids']),'pixel_leakage_count':e['pixel_leakage_count'],'bound_hit':bool(r and abs(abs(d)-policy['computed_bound_px'])<1e-5),'frozen_parameters':r['frozen_parameters'] if r else {'tangent':0.,'log_sx':0.,'log_sy':0.,'rotation':0.},'adaptive_policy':policy})
  rows.append(row)
 cap.release();vw.release();(out/'metrics.json').write_text(json.dumps(rows,indent=2));print(json.dumps({'frames':len(rows),'applicable':sum(x['t1_applicable'] for x in rows),'calls':sum(x['t1_called'] for x in rows),'accepted':sum(x['accepted'] for x in rows)}))
if __name__=='__main__':main()
