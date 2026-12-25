"""Read-only HOLD_LOCAL_T1 shadow replay for frames 95--115 only."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from replay.calibration.pitch_lock.semantic import FEATURES,project
from replay.calibration.pitch_lock.t1 import refine_t1
from replay.calibration.pitch_lock.t1_evidence import spatial_fit_check_evidence

OUT=Path('outputs/validation/stage_02_pitch_lock_candidate/hold_local_t1_shadow_095_115');OUT.mkdir(parents=True,exist_ok=True)
def stats(x):
 x=np.asarray(x,float);return [float(np.median(x)),float(np.percentile(x,90)),float(np.percentile(x,95))] if len(x) else [None]*3
def main():
 temporal={x['frame_id']:x for x in json.load(open('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json'))}; rows=json.load(open('outputs/validation/stage_02_pitch_lock_candidate/physical_line_shadow_095_115/physical_line_shadow_metrics.json')); byframe={}
 for x in rows:byframe.setdefault(x['frame'],[]).append(x)
 cap=cv2.VideoCapture('data/test/sample_match.mp4');fps=cap.get(cv2.CAP_PROP_FPS)or 25;vw=cv2.VideoWriter(str(OUT/'hold_local_t1_shadow_095_115.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/2,(1280,720));records=[]
 for f in range(95,116):
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;meta=temporal[f];H0=np.asarray(meta['homography_pitch_to_image'],float) if meta['homography_pitch_to_image'] else None
  for row in byframe.get(f,[]):
   q=project(H0,np.asarray(FEATURES[row['semantic_id']],float));e=spatial_fit_check_evidence(im,np.asarray(row['endpoints'],float),q,collect_check=True)
   held=meta['state']=='HOLD'; finite=H0 is not None and np.all(np.isfinite(H0)); fit_valid=e is not None and np.isfinite(e['fit_uncertainty']) and e['fit']['valid_count']>0
   eligible=bool(held and finite and row['persistent'] and row['identity_score']>=0 and row['observation_score']>=0 and row['continuity_score']>=0 and row['local_t1_evidence_score']>=.60 and row['topology_consistent'] and fit_valid)
   uncertainty=row['normal_prediction_uncertainty'];motion=row['recent_motion_allowance'];bound=4. if uncertainty is None or motion is None else float(min(20,max(4,4+np.ceil(uncertainty+motion))))
   d=None;Hshadow=H0.copy() if H0 is not None else None;fit_offset=None;check_offset=None;operr=sherr=None;outcome='INSUFFICIENT'
   if e is not None:
    fit_offset=float(e['fit_offset']);check_offset=float(e['check_offset']) if np.isfinite(e['check_offset']) else None
   if eligible:
    r=refine_t1([],np.full(max(1,e['fit']['valid_count']),fit_offset),q[0],q[1],bound);d=float(r['d']);T=np.eye(3);T[:2,2]=r['translation'];Hshadow=T@H0
   if check_offset is not None:
    operr=abs(check_offset);sherr=abs(check_offset+(d or 0));u=e['check_uncertainty'];outcome='INSUFFICIENT' if not np.isfinite(u) else ('CLEAR_IMPROVEMENT' if sherr<operr-u else 'CLEAR_WORSENING' if sherr>operr+u else 'PRESERVED_WITHIN_UNCERTAINTY')
   records.append({'frame':f,'state':meta['state'],'track_id':row['track_id'],'track_age':sum(1 for z in rows if z['track_id']==row['track_id'] and z['frame']<=f),'semantic_id':row['semantic_id'],'persistent':row['persistent'],'score':row['local_t1_evidence_score'],'recent_motion':motion,'uncertainty':uncertainty,'bound':bound,'eligible':eligible,'attempt':eligible,'accepted':eligible,'fit_offset':fit_offset,'check_offset':check_offset,'d':d,'bound_hit':bool(d is not None and abs(abs(d)-bound)<1e-5),'operational_check_error':operr,'shadow_check_error':sherr,'check_uncertainty':e['check_uncertainty'] if e else None,'outcome':outcome,'H_operational':H0.tolist() if H0 is not None else None,'H_shadow':Hshadow.tolist() if Hshadow is not None else None})
  view=im.copy();shown=[x for x in records if x['frame']==f]
  for i,x in enumerate(shown):
   dtext='N/A' if x['d'] is None else f"{x['d']:.2f}"
   text=f"{x['track_id']} {x['semantic_id']} P={x['persistent']} score={x['score']:.2f} b={x['bound']:.0f} d={dtext} {x['outcome']}";cv2.putText(view,text,(15,30+i*27),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2);cv2.putText(view,text,(15,30+i*27),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
  vw.write(cv2.resize(view,(1280,720)))
 cap.release();vw.release();(OUT/'hold_local_t1_shadow_metrics.json').write_text(json.dumps(records,indent=2))
 # Compact OpenCV plots; each track is drawn independently, so boundaries are
 # never visually connected.
 def plot(path, series, title):
  canvas=np.full((600,1200,3),255,np.uint8);cv2.putText(canvas,title,(25,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2);vals=[v for _,_,vs in series for _,v in vs if v is not None and np.isfinite(v)];hi=max(max(vals,default=1),20);lo=min(min(vals,default=0),0)
  for j,(name,col,vs) in enumerate(series):
   pts=[(60+(f-95)*52,550-int((v-lo)/max(hi-lo,1)*470)) for f,v in vs if v is not None and np.isfinite(v)];
   if len(pts)>1:cv2.polylines(canvas,[np.asarray(pts,np.int32)],False,col,2)
   for p in pts:cv2.circle(canvas,p,3,col,-1)
   cv2.putText(canvas,name,(25,60+j*20),cv2.FONT_HERSHEY_SIMPLEX,.43,col,1)
  cv2.imwrite(str(path),canvas)
 motion=[]
 for j,tid in enumerate(sorted({x['track_id'] for x in records})):
  z=[x for x in records if x['track_id']==tid and x['operational_check_error'] is not None];col=((j*71)%255,(j*113)%255,(j*47)%255);motion += [(f'{tid} operational',col,[(x['frame'],x['operational_check_error']) for x in z]),(f'{tid} shadow',tuple(255-c for c in col),[(x['frame'],x['shadow_check_error']) for x in z])]
 plot(OUT/'hold_local_t1_shadow_motion_095_115.png',motion,'Independent CHECK error: operational / shadow')
 z=[x for x in records if x['eligible']];plot(OUT/'hold_local_t1_shadow_bounds_095_115.png',[('motion',(0,0,255),[(x['frame'],x['recent_motion']) for x in z]),('uncertainty',(255,0,0),[(x['frame'],x['uncertainty']) for x in z]),('bound',(0,150,0),[(x['frame'],x['bound']) for x in z]),('|d|',(0,0,0),[(x['frame'],abs(x['d'])) for x in z])],'EXPERIMENTAL_SHADOW_GATE: motion / uncertainty / bound / |d|')
 print(json.dumps({'frames':21,'records':len(records),'eligible':len(z),'output':str(OUT.resolve())}))
if __name__=='__main__':main()
