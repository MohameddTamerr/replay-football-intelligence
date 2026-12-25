"""Conservative semantic association for observed pitch-line segments."""
from dataclasses import dataclass
import cv2, numpy as np

FEATURES={"TOUCHLINE_TOP":((-52.5,34),(52.5,34)),"TOUCHLINE_BOTTOM":((-52.5,-34),(52.5,-34)),"HALFWAY_LINE":((0,-34),(0,34)),"CENTER_CIRCLE":None}
@dataclass
class Segment:
    segment_id:int; endpoints:np.ndarray; orientation:float; length:float; confidence:float; identity:str="UNASSIGNED"
def project(H,p):
 q=(H@np.c_[p,np.ones(len(p))].T).T;return q[:,:2]/q[:,2:3]
def observed_segments(mask):
 ls=cv2.HoughLinesP(mask,1,np.pi/180,28,minLineLength=28,maxLineGap=10)
 if ls is None: ls=[]
 out=[]
 for i,z in enumerate(ls):
  x1,y1,x2,y2=z[0];d=np.array([x2-x1,y2-y1],float);out.append(Segment(i,np.array([[x1,y1],[x2,y2]],float),float(np.arctan2(d[1],d[0])),float(np.linalg.norm(d)),min(1.,np.linalg.norm(d)/200)))
 return out
def associate(H,mask):
 segs=observed_segments(mask); used=set(); found=[]
 for name,line in FEATURES.items():
  if line is None: continue
  p=project(H,np.array(line,float));d=p[1]-p[0];angle=np.arctan2(d[1],d[0]);mid=p.mean(0);best=None
  for s in segs:
   da=abs(np.arctan2(np.sin(s.orientation-angle),np.cos(s.orientation-angle)));da=min(da,abs(np.pi-da));sm=s.endpoints.mean(0);score=np.linalg.norm(sm-mid)/80+da/.35
   if s.segment_id not in used and score<1.0 and (best is None or score<best[0]):best=(score,s)
  if best:
   s=best[1];s.identity=name if best[0]<.55 else "AMBIGUOUS";used.add(s.segment_id);found.append(s)
 return found,segs

def topology_consistent(identities):
    """Visible-only pitch topology: reject mutually impossible line claims."""
    ids=set(identities)
    if "CENTER_CIRCLE" in ids and "HALFWAY_LINE" not in ids: return False
    if "HALFWAY_LINE" in ids and not ({"TOUCHLINE_TOP","TOUCHLINE_BOTTOM"}&ids): return False
    return True

def keypoint_line_support(line_id, keypoints, segment, minimum_confidence=.6):
    """Confidence-weighted keypoints support, never force, an identity."""
    compatible=[k for k in keypoints if k.get("feature") in (line_id, f"{line_id}_INTERSECTION") and k.get("confidence",0)>=minimum_confidence]
    if not compatible:return 0.0
    a,b=segment.endpoints; v=b-a; denom=max(float(v@v),1e-9)
    distances=[]
    for k in compatible:
        p=np.asarray(k["xy"],float); t=np.clip(((p-a)@v)/denom,0,1);distances.append(np.linalg.norm(p-(a+t*v)))
    return float(np.mean([k["confidence"] for k in compatible])*np.exp(-min(distances)/20))
