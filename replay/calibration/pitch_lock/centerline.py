"""Measured painted-stripe centre and width evidence (diagnostics only)."""
from __future__ import annotations
import cv2
import numpy as np

def _unit(v):
 v=np.asarray(v,float);return v/np.linalg.norm(v)

def stripe_profile(frame, point, normal, radius=14):
 """Image-derived white-paint likelihood along one perpendicular cut."""
 n=_unit(normal); offsets=np.arange(-radius,radius+1,dtype=float);xy=np.asarray(point,float)[None,:]+offsets[:,None]*n
 gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(float);sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1].astype(float)
 g=cv2.remap(gray,xy[:,0].astype(np.float32),xy[:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
 s=cv2.remap(sat,xy[:,0].astype(np.float32),xy[:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
 return offsets,(g/255.)*(1.-s/255.),xy

def measure_cross_section(frame, point, normal, radius=14):
 """Locate field→paint→field paired edges or explicitly reject the cut."""
 offsets,score,xy=stripe_profile(frame,point,normal,radius);base=float(np.percentile(score,20));peak=float(score.max());threshold=base+.42*(peak-base)
 ids=set((np.clip(np.rint(xy[:,1]),0,frame.shape[0]-1).astype(int)*frame.shape[1]+np.clip(np.rint(xy[:,0]),0,frame.shape[1]-1).astype(int)).tolist())
 if peak-base<.08:return {"valid":False,"reason":"insufficient_contrast","offsets":offsets,"score":score,"pixel_ids":ids}
 above=np.flatnonzero(score>=threshold);groups=np.split(above,np.where(np.diff(above)>1)[0]+1) if len(above) else []
 pi=int(np.argmax(score));cand=[g for g in groups if len(g)>=2 and g[0]>0 and g[-1]<len(score)-1 and pi in g]
 if len(cand)!=1:return {"valid":False,"reason":"ambiguous_or_missing_paired_edges","offsets":offsets,"score":score,"pixel_ids":ids}
 g=cand[0]
 def cross(i,j):
  return float(offsets[i]+(threshold-score[i])*(offsets[j]-offsets[i])/(score[j]-score[i]))
 left,right=cross(int(g[0]-1),int(g[0])),cross(int(g[-1]),int(g[-1]+1));width=right-left
 if not 1<=width<=20:return {"valid":False,"reason":"unreasonable_width","offsets":offsets,"score":score,"pixel_ids":ids}
 return {"valid":True,"edge_a":left,"edge_b":right,"center":(left+right)/2,"width":width,"offsets":offsets,"score":score,"threshold":threshold,"pixel_ids":ids}

def measure_stripe_region(frame,endpoints,indices,samples=16):
 """Independent width/centre uncertainty for selected line positions only."""
 a,b=np.asarray(endpoints,float);tangent=_unit(b-a);normal=np.array([-tangent[1],tangent[0]]);ts=np.linspace(.08,.92,samples);records=[];valid=[]
 for i in np.asarray(indices,int):
  if 0<=i<samples:
   r=measure_cross_section(frame,a+ts[i]*(b-a),normal);r['t']=float(ts[i]);records.append(r)
   if r['valid']:valid.append(r)
 pixel_ids=set().union(*(r['pixel_ids'] for r in records)) if records else set()
 if not valid:return {"state":"NO_WIDTH_EVIDENCE","records":records,"valid_count":0,"width":np.array([]),"uncertainty":float('inf'),"normal":normal,"pixel_ids":pixel_ids}
 widths=np.array([r['width'] for r in valid]);centres=np.array([r['center'] for r in valid])
 csem=np.std(centres,ddof=1)/np.sqrt(len(centres)) if len(centres)>1 else np.inf
 edge=np.median(widths)*.08/np.sqrt(len(widths));stable=np.std(widths,ddof=1)*.25/np.sqrt(len(widths)) if len(widths)>1 else np.inf
 return {"state":"WIDTH_EVIDENCE" if len(valid)>=3 else "PARTIAL_WIDTH_EVIDENCE","records":records,"valid_count":len(valid),"width":widths,"center":float(np.median(centres)),"uncertainty":float(np.sqrt(csem*csem+edge*edge+stable*stable)),"normal":normal,"pixel_ids":pixel_ids,"summary":{"median":float(np.median(widths)),"p10":float(np.percentile(widths,10)),"p90":float(np.percentile(widths,90))}}

def edge_to_center_bias(widths):
 widths=np.asarray(widths,float);return float(np.median(widths)/2) if len(widths) else float('nan')

def classify_change(predicted,refined,uncertainty):
 if not np.isfinite(uncertainty):return "INSUFFICIENT_UNCERTAINTY_EVIDENCE"
 if refined-predicted < -uncertainty:return "CLEAR_IMPROVEMENT"
 if refined-predicted > uncertainty:return "CLEAR_WORSENING"
 return "PRESERVED_WITHIN_UNCERTAINTY"
