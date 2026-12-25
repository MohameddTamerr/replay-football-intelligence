from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from replay.schemas.gamestate import GameStateFrame

def read(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 base=ROOT/'outputs/validation/cv41/known_true_replay_fullspan'
 video=ROOT/'data/test/known_true_replay.mp4'
 rows=read(base/'continuous_game_state.jsonl'); cal=read(base/'calibration_timeline.jsonl')
 segs=read(ROOT/'outputs/validation/cv40/stage_b/run_002/known_true_replay/cv40_segment_manifest.jsonl')
 assert len(rows)==2125 and all(int(x['frame_id'])==i for i,x in enumerate(rows))
 assert all(int(x['timestamp_ms'])==round(i*40) for i,x in enumerate(rows))
 assert {x.get('metadata',{}).get('source_video_sha256') for x in rows}=={sha(video)}
 segments={str(s['segment_id']):s for s in segs}
 prev=None; boundaries=0; mode_counts=Counter(); excluded=Counter(); world_count=0; entity_samples=Counter(); validated_schema=0
 for i,row in enumerate(rows):
  meta=row.get('metadata',{}); sid=str(meta.get('broadcast_segment_id'))
  assert sid in segments
  if sid!=prev: boundaries+=1
  prev=sid
  mode=str(row['calibration_mode']); mode_counts[mode]+=1
  s=segments[sid]
  if s.get('tracking_suitability')!='TRACKABLE_LIVE':
   excluded[str(s.get('tracking_suitability','UNKNOWN'))]+=1
   assert mode=='UNAVAILABLE'
  if mode=='UNAVAILABLE':
   assert all(e.get('pitch_x') is None and e.get('pitch_y') is None for e in row.get('entities',[]))
   if row.get('ball'): assert row['ball'].get('pitch_x') is None and row['ball'].get('pitch_y') is None
  else:
   world_count+=1
   assert s.get('tracking_suitability')=='TRACKABLE_LIVE'
  for e in row.get('entities',[]):
   entity_samples['INFERRED' if e.get('is_predicted') else 'OBSERVED']+=1
   if e.get('pitch_x') is not None: assert e.get('pitch_y') is not None; entity_samples['WITH_WORLD_COORDINATE']+=1
   else: entity_samples['WITHOUT_WORLD_COORDINATE']+=1
  GameStateFrame.model_validate(row); validated_schema+=1
 direct_by_frame={int(x['frame_id']):x for x in cal}
 assert len(direct_by_frame)==len(cal)
 for item in cal:
  fid=int(item['frame_id']); s=segments[str(item['segment_id'])]
  assert s.get('tracking_suitability')=='TRACKABLE_LIVE'
  assert int(s['start_frame'])<=fid<=int(s['end_frame'])
  if item['mode']=='INTERPOLATED':
   a,b=map(int,item['anchor_frames']); assert b-a<=12
   assert str(segments[str(item['segment_id'])]['segment_id'])==str(rows[a]['metadata']['broadcast_segment_id'])==str(rows[b]['metadata']['broadcast_segment_id'])
  else: assert item['mode']=='DIRECT' and item['anchor_frames']==[fid]
 report={'schema_version':'replay.cv41.continuous-validation.v1','status':'PASS_WITH_UNKNOWN_INTERVALS','source_sha256':sha(video),'frame_count':len(rows),'timeline_seconds':round((rows[-1]['timestamp_ms']-rows[0]['timestamp_ms'])/1000,3),'full_source_duration_seconds':85.0,'segment_boundaries_including_t0':boundaries,'camera_cuts_reported_by_segment_manifest':max(0,boundaries-1),'calibration_modes':dict(mode_counts),'frames_with_accepted_calibration':world_count,'accepted_calibration_frame_coverage_percent':round(world_count/len(rows)*100,2),'trackable_live_frames':sum(int(s['end_frame'])-int(s['start_frame'])+1 for s in segs if s.get('tracking_suitability')=='TRACKABLE_LIVE'),'excluded_frames':dict(excluded),'entity_samples':dict(entity_samples),'game_state_schema_validated_frames':validated_schema,'calibration_anchor_policy':'direct learned samples plus ≤12-frame interpolation between successful anchors in same TRACKABLE_LIVE segment only','independent_world_coordinate_accuracy':'UNAVAILABLE','synthetic_or_cross-cut_positions_added':0}
 out=base/'scenario_validation.json'; out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(report,indent=2))
 return 0
if __name__=='__main__': raise SystemExit(main())
