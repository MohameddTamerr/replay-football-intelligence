"""Shadow-only, shot-local physical painted-line tracking.

The tracker has no write path into calibration: its outputs are diagnostics
only.  It consumes FIT/operational observations and deliberately discards
unknown (including CHECK) fields at its input boundary.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np

def _angle(a, b):
    d=abs(np.arctan2(np.sin(a-b),np.cos(a-b))); return float(min(d,abs(np.pi-d)))
def _allowance(values):
    if not values:return None
    a=np.asarray(values,float); m=float(np.median(a)); return float(m+1.4826*np.median(abs(a-m)))
def _overlap(a,b):
    la=float(np.linalg.norm(a[1]-a[0])); lb=float(np.linalg.norm(b[1]-b[0]))
    if min(la,lb)<1e-6:return 0.
    g=min(np.linalg.norm(a[0]-b[0])+np.linalg.norm(a[1]-b[1]),np.linalg.norm(a[0]-b[1])+np.linalg.norm(a[1]-b[0]))/2
    return float(np.clip(1-g/max(la,lb),0,1))

@dataclass
class Track:
    id:str; last_frame:int; endpoints:np.ndarray; midpoint:np.ndarray; orientation:float; normal_pos:float
    hypotheses:dict=field(default_factory=dict); history:list=field(default_factory=list); missing:int=0

class PhysicalLineTracker:
    """Associate physical paint geometry, never semantic equality, across frames."""
    def __init__(self,max_missing=2,motion_window=5):
        self.tracks={};self.next_id=1;self.max_missing=max_missing;self.motion_window=motion_window
    def reset(self):self.tracks={}
    def _safe(self,o):
        # CHECK evidence is structurally excluded, even if a caller supplies it.
        keys={'frame','semantic_id','endpoints','mid','orientation','normal_pos','predicted_normal_pos','association_score','topology_consistent','fit_count','fit_span','fit_uncertainty','segment_length','field_mask_purity','line_fit_consistency','canonical_compatibility','keypoint_support','image_motion'}
        x={k:v for k,v in o.items() if k in keys}; x['mid']=np.asarray(x['mid'],float);x['endpoints']=np.asarray(x.get('endpoints',[x['mid'],x['mid']]),float)
        for k in ('field_mask_purity','line_fit_consistency','canonical_compatibility','keypoint_support'):x.setdefault(k,0.)
        x.setdefault('image_motion',None);return x
    def _new(self,o):
        t=Track(f'LINE_TRACK_{self.next_id:03d}',o['frame'],o['endpoints'],o['mid'],o['orientation'],o['normal_pos']);self.next_id+=1;self.tracks[t.id]=t;return t
    def _match(self,o,used):
        candidates=[]
        for t in self.tracks.values():
            if t.id in used or t.missing>self.max_missing:continue
            dm=float(np.linalg.norm(o['mid']-t.midpoint));da=_angle(o['orientation'],t.orientation);dn=abs(o['normal_pos']-t.normal_pos)
            if dm>80 or da>.20 or dn>80:continue # physical impossibility gates
            c={'endpoint_proximity':float(np.exp(-dm/40)),'orientation_compatibility':float(np.exp(-da/.10)),'normal_position_compatibility':float(np.exp(-dn/40)),'spatial_overlap':_overlap(o['endpoints'],t.endpoints),'canonical_compatibility':float(np.clip(o['canonical_compatibility'],0,1)),'topology_consistency':float(bool(o['topology_consistent'])),'image_motion_compatibility':.5 if o['image_motion'] is None else float(np.clip(o['image_motion'],0,1))}
            cost=(1-c['endpoint_proximity'])+(1-c['orientation_compatibility'])+(1-c['normal_position_compatibility'])+.4*(1-c['spatial_overlap'])+.25*(1-c['canonical_compatibility'])+.15*(1-c['topology_consistency'])+.1*(1-c['image_motion_compatibility'])
            candidates.append((cost,t,c))
        return min(candidates,key=lambda z:z[0]) if candidates else None
    def update(self,observations,*,hard_reset=False):
        if hard_reset:self.reset()
        obs=[self._safe(o) for o in observations]
        for t in self.tracks.values():t.missing+=1
        out=[];used=set()
        for o in obs:
            m=self._match(o,used)
            if m is None:t,state,c,cost=self._new(o),'NEW',{},None
            else:cost,t,c=m;state='CONTINUING' if cost<1.75 else 'AMBIGUOUS_CONTINUATION'
            used.add(t.id);t.missing=0;t.last_frame=o['frame'];t.endpoints,t.midpoint=o['endpoints'],o['mid'];t.orientation,t.normal_pos=o['orientation'],o['normal_pos']
            for k in list(t.hypotheses):t.hypotheses[k]*=.92
            evidence=max(.05,1-o['association_score'])*(.55+.25*o['canonical_compatibility']+.15*float(o['topology_consistent'])+.05*o['keypoint_support'])
            t.hypotheses[o['semantic_id']]=t.hypotheses.get(o['semantic_id'],0)+evidence; total=sum(t.hypotheses.values())or 1; hyp={k:v/total for k,v in t.hypotheses.items()};ranked=sorted(hyp.values(),reverse=True);margin=ranked[0]-(ranked[1] if len(ranked)>1 else 0)
            prev=t.history[-self.motion_window:]; pos=[x['normal_pos'] for x in prev]+[o['normal_pos']];recent=_allowance([abs(b-a) for a,b in zip(pos,pos[1:])]);res=float(o['predicted_normal_pos']-o['normal_pos']);rs=[x['prediction_residual'] for x in prev];unc=None if len(rs)<2 else float(_allowance([abs(x) for x in rs])+o['fit_uncertainty'])
            oc={'fit_cross_sections':float(np.clip(o['fit_count']/8,0,1)),'fit_span':float(np.clip(o['fit_span']/60,0,1)),'centerline_precision':float(np.exp(-o['fit_uncertainty'])),'field_mask_purity':float(np.clip(o['field_mask_purity'],0,1)),'segment_support':float(np.clip(o['segment_length']/160,0,1)),'line_fit_consistency':float(np.clip(o['line_fit_consistency'],0,1))}; observation=float(np.mean(list(oc.values())))
            ic={'hypothesis_margin':float(margin),'canonical_compatibility':o['canonical_compatibility'],'topology_consistency':float(o['topology_consistent']),'orientation_compatibility':c.get('orientation_compatibility',.5),'keypoint_support':o['keypoint_support'],'temporal_hypothesis_consistency':float(ranked[0])};identity=float(np.mean(list(ic.values())))
            cc={'track_age':float(np.clip(len(t.history)/4,0,1)),'endpoint_agreement':c.get('endpoint_proximity',0),'orientation_stability':c.get('orientation_compatibility',0),'normal_position_consistency':c.get('normal_position_compatibility',0),'association_margin':float(np.clip(1-(cost or 2)/2,0,1)),'missing_history':float(np.exp(-t.missing))};continuity=float(np.mean(list(cc.values())))
            item={**o,'track_id':t.id,'state':state,'hypotheses':hyp,'identity_score':identity,'identity_score_type':'HEURISTIC_IDENTITY_SCORE','identity_components':ic,'observation_score':observation,'observation_score_type':'HEURISTIC_OBSERVATION_SCORE','observation_components':oc,'continuity_score':continuity,'continuity_score_type':'HEURISTIC_CONTINUITY_SCORE','continuity_components':cc,'local_t1_evidence_score':float(min(identity,observation,continuity)),'persistent':len(t.history)>=1 and state=='CONTINUING','recent_motion_allowance':recent,'motion_history_window_frames':self.motion_window,'prediction_residual':res,'normal_prediction_uncertainty':unc,'normal_prediction_uncertainty_state':'AVAILABLE' if unc is not None else 'UNAVAILABLE','association_cost':cost,'association_components':c}
            t.history.append(item);out.append(item)
        return out
