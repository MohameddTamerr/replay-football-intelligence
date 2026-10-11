"""Generate shadow-only physical-line tracking diagnostics for frames 95--115."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from replay.calibration.pitch_lock.registration import observe_pitch_lines
from replay.calibration.pitch_lock.semantic import FEATURES,associate,project,topology_consistent
from replay.calibration.pitch_lock.t1_evidence import spatial_fit_check_evidence
from replay.calibration.pitch_lock.physical_line_tracker import PhysicalLineTracker
def main():
 out=Path('outputs/validation/stage_02_pitch_lock_candidate/physical_line_shadow_095_115');out.mkdir(parents=True,exist_ok=True);rec={int(x['frame_id']):x for x in json.load(open('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json'))};cap=cv2.VideoCapture('data/test/sample_match.mp4');fps=cap.get(cv2.CAP_PROP_FPS)or 25;vw=cv2.VideoWriter(str(out/'physical_line_tracks_095_115.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/2,(1280,720));tracker=PhysicalLineTracker();rows=[]
 for f in range(95,116):
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;meta=rec[f];obs=[]
  hard=meta['state'] in ('SEARCHING','REACQUIRE') or meta.get('cut_reset',False)
  if meta['homography_pitch_to_image']:
   _,mask,_=observe_pitch_lines(im);H=np.asarray(meta['homography_pitch_to_image'],float);found,_=associate(H,mask)
   for s in found:
    if s.identity not in FEATURES or FEATURES[s.identity] is None:continue
    q=project(H,np.asarray(FEATURES[s.identity],float));e=spatial_fit_check_evidence(im,s.endpoints,q,collect_check=False)
    if not e:continue
    n=e['normal'];mid=s.endpoints.mean(0);pred=q.mean(0);da=abs(np.arctan2(np.sin(s.orientation-np.arctan2((q[1]-q[0])[1],(q[1]-q[0])[0])),np.cos(s.orientation-np.arctan2((q[1]-q[0])[1],(q[1]-q[0])[0]))));da=min(da,abs(np.pi-da));score=float(np.linalg.norm(mid-pred)/80+da/.35)
    obs.append({'frame':f,'semantic_id':s.identity,'endpoints':s.endpoints,'mid':mid,'orientation':s.orientation,'normal_pos':float((mid+e['fit']['center']*n)@n),'predicted_normal_pos':float(pred@n),'association_score':score,'canonical_compatibility':float(np.exp(-score)),'topology_consistent':topology_consistent([x.identity for x in found]),'fit_count':e['fit']['valid_count'],'fit_span':s.length*.5,'fit_uncertainty':e['fit_uncertainty'],'field_mask_purity':1.0,'line_fit_consistency':float(np.exp(-abs(e['fit_offset'])/8.0)),'segment_length':s.length})
  items=tracker.update(obs,hard_reset=hard);rows.extend([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in x.items() if k!='mid'}|{'mid':x['mid'].tolist()} for x in items]);view=im.copy()
  for i,x in enumerate(items):cv2.putText(view,f"{x['track_id']} {x['semantic_id']} I{x['identity_score']:.2f} O{x['observation_score']:.2f} C{x['continuity_score']:.2f} L{x['local_t1_evidence_score']:.2f} {'PERSISTENT' if x['persistent'] else 'NEW'} n={x['normal_pos']:.1f}",(18,35+i*28),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2)
  vw.write(cv2.resize(view,(1280,720)))
 cap.release();vw.release();(out/'physical_line_shadow_metrics.json').write_text(json.dumps(rows,indent=2))
 tids=sorted({x['track_id'] for x in rows});canvas=np.full((500,1200,3),255,np.uint8);cv2.putText(canvas,'Physical-line shadow track timeline',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
 for j,tid in enumerate(tids):
  y=75+j*55;cv2.putText(canvas,tid,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1);z=[x for x in rows if x['track_id']==tid];pts=[]
  for x in z:
   px=60+(x['frame']-95)*52;pts.append((px,y));cv2.putText(canvas,x['semantic_id'].replace('TOUCHLINE_','T_')[:8],(px-16,y-9),cv2.FONT_HERSHEY_SIMPLEX,.32,(0,0,0),1)
  if len(pts)>1:cv2.polylines(canvas,[np.asarray(pts,np.int32)],False,(0,120,0),2)
  for p in pts:cv2.circle(canvas,p,4,(0,0,255),-1)
 cv2.imwrite(str(out/'physical_line_track_timeline_095_115.png'),canvas)
 motion=np.full((500,1200,3),255,np.uint8);cv2.putText(motion,'FIT centerline normal position / motion uncertainty',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
 vals=[x['normal_pos'] for x in rows];lo,hi=min(vals),max(vals);rng=max(hi-lo,1.)
 for j,tid in enumerate(tids):
  z=[x for x in rows if x['track_id']==tid];pts=[(60+(x['frame']-95)*52,460-int((x['normal_pos']-lo)/rng*360)) for x in z]
  col=((j*67)%255,(j*113)%255,(j*37)%255)
  if len(pts)>1:cv2.polylines(motion,[np.asarray(pts,np.int32)],False,col,2)
  for p in pts:cv2.circle(motion,p,3,col,-1)
 cv2.imwrite(str(out/'physical_line_motion_uncertainty_095_115.png'),motion);print(json.dumps({'frames':21,'tracks':len({x['track_id'] for x in rows}),'rows':len(rows),'output':str(out.resolve())}))
if __name__=='__main__':main()
