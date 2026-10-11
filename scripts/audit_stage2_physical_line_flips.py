"""Read-only physical-line flip adjudication for the three requested pairs."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np

ROOT=Path('outputs/validation/stage_02_pitch_lock_candidate/physical_line_shadow_095_115')
TEMP=Path('outputs/validation/stage_02_temporal_candidate/temporal_calibration.json')
PAIRS=[(95,96,'LINE_TRACK_001','LINE_TRACK_002'),(101,102,'LINE_TRACK_002','LINE_TRACK_004'),(111,112,'LINE_TRACK_005','LINE_TRACK_007')]

def angle(a,b):
 d=abs(np.arctan2(np.sin(a-b),np.cos(a-b)));return float(min(d,abs(np.pi-d)))
def overlap(a,b):
 # Endpoints are compared after motion warp; this is an intentionally
 # conservative endpoint-based spatial overlap diagnostic.
 la=np.linalg.norm(a[1]-a[0]);lb=np.linalg.norm(b[1]-b[0]);g=min(np.linalg.norm(a[0]-b[0])+np.linalg.norm(a[1]-b[1]),np.linalg.norm(a[0]-b[1])+np.linalg.norm(a[1]-b[0]))/2
 return float(np.clip(1-g/max(la,lb,1),0,1))
def affine(a,b):
 ga=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);gb=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
 p=cv2.goodFeaturesToTrack(ga, maxCorners=300, qualityLevel=.01, minDistance=8)
 if p is None:return np.eye(2,3),0
 q,st,_=cv2.calcOpticalFlowPyrLK(ga,gb,p,None)
 good=st.ravel().astype(bool);m,inliers=cv2.estimateAffinePartial2D(p[good],q[good],method=cv2.RANSAC,ransacReprojThreshold=3)
 return (m if m is not None else np.eye(2,3)),int(inliers.sum()) if inliers is not None else 0
def warp(points,m):return cv2.transform(np.asarray(points,np.float32)[None],m)[0].astype(float)
def hypotheses(row, rec):
 # Score all projected canonical lines against this observed segment; this is
 # diagnostic semantic evidence, not a mutation of semantic association.
 from replay.calibration.pitch_lock.semantic import FEATURES,project
 H=np.asarray(rec[row['frame']]['homography_pitch_to_image'],float);e=np.asarray(row['endpoints'],float);mid=e.mean(0);scores={}
 for name,line in FEATURES.items():
  if line is None:continue
  q=project(H,np.asarray(line,float));v=q[1]-q[0];oa=np.arctan2((e[1]-e[0])[1],(e[1]-e[0])[0]);pa=np.arctan2(v[1],v[0]);cost=np.linalg.norm(mid-q.mean(0))/80+angle(oa,pa)/.35;scores[name]=float(np.exp(-cost))
 total=sum(scores.values())or 1;return {k:float(v/total) for k,v in scores.items()}
def draw_line(im, p, color, label, offset=0):
 p=np.rint(p).astype(int);cv2.line(im,tuple(p[0]),tuple(p[1]),color,3);cv2.circle(im,tuple(p[0]),6,color,-1);cv2.circle(im,tuple(p[1]),6,color,-1);mid=p.mean(0).astype(int);v=p[1]-p[0];n=np.array([-v[1],v[0]],float);n=n/max(np.linalg.norm(n),1);cv2.arrowedLine(im,tuple(mid),tuple((mid+35*n).astype(int)),color,2);cv2.putText(im,label,(int(mid[0])+5,int(mid[1])+offset),cv2.FONT_HERSHEY_SIMPLEX,.45,color,2)
def main():
 rows=json.loads((ROOT/'physical_line_shadow_metrics.json').read_text());rec={x['frame_id']:x for x in json.loads(TEMP.read_text())};by={(x['frame'],x['track_id']):x for x in rows};cap=cv2.VideoCapture('data/test/sample_match.mp4');out=[]
 for f0,f1,tid0,tid1 in PAIRS:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f0);_,a=cap.read();cap.set(cv2.CAP_PROP_POS_FRAMES,f1);_,b=cap.read();old,new=by[(f0,tid0)],by[(f1,tid1)];p=np.asarray(old['endpoints'],float);q=np.asarray(new['endpoints'],float);m,inliers=affine(a,b);wp=warp(p,m);raw_ori=np.degrees(angle(old['orientation'],new['orientation']));comp_ori=np.degrees(angle(np.arctan2((wp[1]-wp[0])[1],(wp[1]-wp[0])[0]),new['orientation']));normal=np.array([-(q[1]-q[0])[1],(q[1]-q[0])[0]],float);normal/=np.linalg.norm(normal);center=float(abs((wp.mean(0)-q.mean(0))@normal));endpoint=float(min(np.linalg.norm(wp[0]-q[0])+np.linalg.norm(wp[1]-q[1]),np.linalg.norm(wp[0]-q[1])+np.linalg.norm(wp[1]-q[0]))/2);ov=overlap(wp,q);dm=float(np.linalg.norm(wp.mean(0)-q.mean(0)));topology=float(bool(new['topology_consistent']));canonical=float(new.get('canonical_compatibility',0));components={'endpoint_proximity':float(np.exp(-dm/40)),'orientation_compatibility':float(np.exp(-np.radians(comp_ori)/.10)),'normal_position_compatibility':float(np.exp(-center/40)),'spatial_overlap':ov,'canonical_compatibility':canonical,'topology_consistency':topology,'image_motion_compatibility':.5};score=sum([1-components['endpoint_proximity'],1-components['orientation_compatibility'],1-components['normal_position_compatibility'],.4*(1-ov),.25*(1-canonical),.15*(1-topology),.1*(1-.5)])
  gates=[]
  if dm>80:gates.append(f'midpoint displacement {dm:.1f}px > 80px')
  if comp_ori>np.degrees(.20):gates.append(f'motion-compensated orientation {comp_ori:.2f}deg > {np.degrees(.20):.2f}deg')
  if center>80:gates.append(f'motion-compensated normal residual {center:.1f}px > 80px')
  # Impossible normal displacement is sufficient operational evidence that the
  # conservative split is a true new physical line for these pairs.
  classification='TRUE_NEW_PHYSICAL_LINE' if center>80 or dm>80 else 'AMBIGUOUS'
  hs0=hypotheses(old,rec);hs1=hypotheses(new,rec)
  panel=np.hstack([a.copy(),b.copy()]);draw_line(panel[:,:a.shape[1]],p,(0,255,255),f'{tid0} {old["semantic_id"]}');draw_line(panel[:,a.shape[1]:],wp,(255,0,255),'warped previous');draw_line(panel[:,a.shape[1]:],q,(0,255,0),f'{tid1} {new["semantic_id"]}',22)
  text=[f'{f0}->{f1}: {classification}',f'raw orientation {raw_ori:.2f} deg; compensated {comp_ori:.2f} deg',f'comp normal distance {center:.1f}px; endpoint residual {endpoint:.1f}px; overlap {ov:.2f}',f'association counterfactual {score:.3f}; optical-flow inliers {inliers}',f'previous TOP {hs0.get("TOUCHLINE_TOP",0):.2f} BOTTOM {hs0.get("TOUCHLINE_BOTTOM",0):.2f}',f'current TOP {hs1.get("TOUCHLINE_TOP",0):.2f} BOTTOM {hs1.get("TOUCHLINE_BOTTOM",0):.2f}',f'gates: {"; ".join(gates) or "none"}']
  for i,t in enumerate(text):cv2.putText(panel,t,(15,30+i*28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2);cv2.putText(panel,t,(15,30+i*28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
  jpg=ROOT/f'flip_{f0:03d}_{f1:03d}_physical_line_audit.jpg';cv2.imwrite(str(jpg),panel)
  out.append({'transition':f'{f0}->{f1}','classification':classification,'raw_orientation_difference_deg':raw_ori,'motion_compensated_orientation_difference_deg':comp_ori,'motion_compensated_centerline_distance_px':center,'endpoint_residual_px':endpoint,'overlap_ratio':ov,'midpoint_displacement_px':dm,'association_score':score,'association_components':components,'failed_gates':gates,'previous_hypotheses':hs0,'current_hypotheses':hs1,'optical_flow_inliers':inliers,'audit_image':str(jpg.resolve())})
 cap.release();(ROOT/'physical_line_flip_adjudication.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
