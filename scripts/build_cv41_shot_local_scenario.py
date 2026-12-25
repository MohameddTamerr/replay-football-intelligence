"""Build an experimental, shot-local 85 s scenario from matched upstream data.

Only directly estimated calibration samples are used as anchors. Matrix
interpolation is bounded to adjacent successful 2 Hz anchors within the same
CV40 segment; no player/ball trajectory interpolation is performed.
"""
from __future__ import annotations
import hashlib, json, math, platform, sys, time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import cv2
from replay.cv41.shot_local import expand_segment_calibrations, project_point

VIDEO=ROOT/'data/test/known_true_replay.mp4'
DETECTIONS=ROOT/'outputs/known_true_replay/detections/detections.jsonl'
DETECTION_RUN=ROOT/'outputs/known_true_replay/detections/detection_run.json'
TRACKS=ROOT/'outputs/known_true_replay/tracking/tracks.jsonl'
ATTRS=ROOT/'outputs/known_true_replay/identity/track_attributes.json'
CALIBRATION=ROOT/'outputs/validation/cv41/learned_known_true_replay_2hz/direct_calibration_samples.jsonl'
SEGMENTS=ROOT/'outputs/validation/cv40/stage_b/run_002/known_true_replay/cv40_segment_manifest.jsonl'
OUT=ROOT/'outputs/validation/cv41/known_true_replay_fullspan'
MAX_ANCHOR_GAP=12  # one 2 Hz sampling interval; never bridges a failed sample

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def read_jsonl(path):
 return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def segment_for(fid, segments):
 return next((s for s in segments if int(s['start_frame'])<=fid<=int(s['end_frame'])),None)
def main():
 started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
 video_hash=sha(VIDEO); det_meta=json.loads(DETECTION_RUN.read_text(encoding='utf-8'))
 if det_meta.get('source_video_sha256')!=video_hash: raise ValueError('detection artifact source hash mismatch')
 segs=read_jsonl(SEGMENTS); hashes={str(x.get('source_video_sha256','')) for x in segs}
 if hashes!={video_hash}: raise ValueError('broadcast segment source hash mismatch')
 if int(segs[0]['start_frame'])!=0 or int(segs[-1]['end_frame'])!=2124 or any(int(b['start_frame'])!=int(a['end_frame'])+1 for a,b in zip(segs,segs[1:])):
  raise ValueError('segment manifest does not partition the complete source timeline')
 cap=cv2.VideoCapture(str(VIDEO))
 frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=float(cap.get(cv2.CAP_PROP_FPS)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
 cap.release()
 if frame_count!=2125 or fps!=25.0: raise ValueError('unexpected source metadata')
 det_rows=read_jsonl(DETECTIONS); track_rows=read_jsonl(TRACKS); cal_rows=read_jsonl(CALIBRATION)
 if len(det_rows)!=frame_count or len(track_rows)!=frame_count: raise ValueError('detections/tracks do not span the source frame count')
 det_ids={(int(frame['frame_id']),str(d.get('detection_id'))) for frame in det_rows for d in frame.get('detections',[])}
 linked_ids={(int(frame['frame_id']),str(t.get('detection_id'))) for frame in track_rows for t in frame.get('tracks',[]) if t.get('detection_id') is not None}
 mismatched_track_detection_ids=sorted(linked_ids-det_ids)
 track_by_frame={int(x['frame_id']):x for x in track_rows}
 for row in cal_rows:
  fid=int(row['frame_id'])
  if int(row.get('timestamp_ms',-1))!=int(round(fid*1000/fps)): raise ValueError(f'calibration timestamp mismatch at frame {fid}')
 cal_index,invalid_interpolation_count=expand_segment_calibrations(segs,cal_rows,max_anchor_gap=MAX_ANCHOR_GAP)
 calibration_sidecar=[]
 direct_count=sum(c['mode']=='DIRECT' for c in cal_index.values())
 interpolated_count=sum(c['mode']=='INTERPOLATED' for c in cal_index.values())
 for fid,c in sorted(cal_index.items()):
  calibration_sidecar.append({'frame_id':fid,'segment_id':c['segment_id'],'mode':c['mode'],'confidence':c['confidence'],'anchor_frames':c['anchor_frames'],'homography_image_to_pitch':c['H_i2p'].tolist(),'homography_pitch_to_image':c['H_p2i'].tolist(),'independent_accuracy':'UNVERIFIED'})
 (OUT/'calibration_timeline.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in calibration_sidecar),encoding='utf-8')

 attrs=json.loads(ATTRS.read_text(encoding='utf-8')); attr_rows=attrs.get('tracks',attrs if isinstance(attrs,list) else [])
 attrs_by_id={int(a['track_id']):a for a in attr_rows if a.get('track_id') is not None}
 rows=[]; modes=Counter(); suitability_counts=Counter(); position_counts=Counter(); entity_observation_counts=Counter(); cut_frames=[]
 previous_segment=None
 for fid in range(frame_count):
  tr=track_by_frame[fid]; ts=int(tr.get('timestamp_ms',round(fid*1000/fps)))
  if ts!=int(round(fid*1000/fps)): raise ValueError(f'timestamp mismatch at frame {fid}')
  seg=segment_for(fid,segs); sid=str(seg['segment_id']); suitability=str(seg.get('tracking_suitability','UNKNOWN')).upper()
  if sid!=previous_segment: cut_frames.append(fid)
  previous_segment=sid; suitability_counts[suitability]+=1
  cal=cal_index.get(fid); mode=cal['mode'] if cal else 'UNAVAILABLE'; modes[mode]+=1
  entities=[]; ball=None
  for t in tr.get('tracks',[]):
   role=str(t.get('class_name','unknown')).lower(); box=t.get('bbox') or {}
   if not all(k in box for k in ('x1','y1','x2','y2')): continue
   box2={k:float(box[k]) for k in ('x1','y1','x2','y2')}
   observed=not bool(t.get('is_predicted',False)); conf=float(t.get('confidence',box.get('confidence',0.0)) or 0.0)
   if cal:
    anchor=[(box2['x1']+box2['x2'])/2.0,box2['y2']] if role!='ball' else [(box2['x1']+box2['x2'])/2.0,(box2['y1']+box2['y2'])/2.0]
    xy=project_point(cal['H_i2p'],anchor)
   else: anchor=[(box2['x1']+box2['x2'])/2.0,box2['y2']]; xy=None
   on_pitch=bool(xy is not None and abs(xy[0])<=52.5 and abs(xy[1])<=34.0)
   status='NO_CALIBRATION' if xy is None else 'VALID_ON_PITCH' if on_pitch else 'VALID_OFF_PITCH'
   source={'source_video_sha256':video_hash,'upstream_track_id':t.get('track_id'),'detection_id':t.get('detection_id'),'tracking_state':'OBSERVED' if observed else 'INFERRED','physical_identity_status':'UNKNOWN','segment_id':sid,'calibration_anchor_frames':cal['anchor_frames'] if cal else None}
   if role=='ball':
    normalized_ball_box={k:box2[k]/(width if k.startswith('x') else height) for k in ('x1','y1','x2','y2')}
    if xy is not None:
     ball={'track_id':t.get('track_id'),'bbox':normalized_ball_box,'image_center':anchor,'pitch_x':xy[0],'pitch_y':xy[1],'pitch_z':0.0,'is_predicted':not observed,'detection_id':t.get('detection_id'),'source':'DETECTED' if observed else 'PREDICTED_KALMAN','projection_status':status,'ground_plane_assumption':True,'confidence':conf,'metadata':{'calibration_mode':mode,'bbox_coordinate_system':'normalized_image_0_to_1','coordinate_status':'experimental shot-local projection','physical_ball_identity_status':'UNKNOWN'}}
    else:
     ball={'track_id':t.get('track_id'),'bbox':normalized_ball_box,'image_center':anchor,'pitch_x':None,'pitch_y':None,'is_predicted':not observed,'detection_id':t.get('detection_id'),'source':'DETECTED' if observed else 'PREDICTED_KALMAN','projection_status':'NO_CALIBRATION','ground_plane_assumption':True,'confidence':conf,'metadata':{'calibration_mode':'UNAVAILABLE','bbox_coordinate_system':'normalized_image_0_to_1','reason':'no acceptable direct or bounded same-segment calibration'}}
    continue
   tid=int(t.get('track_id',-1)); attr=attrs_by_id.get(tid,{})
   team=attr.get('team') if isinstance(attr.get('team'),dict) else {}
   ent={'track_id':tid,'track_label':f'T{tid:03d}','class_name':role,'role_hint':t.get('role_hint','unknown'),'team_label':team.get('label'),'team_confidence':team.get('confidence'),'jersey_number':None,'jersey_confidence':None,'jersey_status':(attr.get('jersey') or {}).get('status','UNKNOWN') if isinstance(attr.get('jersey'),dict) else 'UNKNOWN','player_id':None,'team_id':None,'image_bbox':box2,'image_anchor_point':anchor,'pitch_x':xy[0] if xy else None,'pitch_y':xy[1] if xy else None,'pitch_position_raw':xy,'pitch_position_filtered':None,'projection_status':status,'projection_confidence':None,'is_predicted':not observed,'detection_id':t.get('detection_id'),'tracker_active':True,'continuity_eligible':observed,'tactical_analysis_eligible':observed and xy is not None,'analysis_eligible':observed and xy is not None,'lifecycle_state':'OBSERVED' if observed else 'PREDICTED_UNVERIFIED','prediction_age_frames':int((t.get('metadata') or {}).get('time_since_update',0) or 0),'tracking_confidence':conf,'source_provenance':source,'metadata':{'calibration_mode':mode,'team_label_provenance':team.get('method'),'team_identity_unverified':True,'interpolated_player_positions':False}}
   entities.append(ent); position_counts['PLAYER_POSITION_AVAILABLE' if xy is not None else 'PLAYER_POSITION_UNKNOWN']+=1
   entity_observation_counts['OBSERVED' if observed else 'INFERRED']+=1
  row={'schema_version':'2.0.0','frame_id':fid,'timestamp_ms':ts,'shot_id':int(sid.split('_')[-1]) if sid.split('_')[-1].isdigit() else None,'calibration_status':'VALID' if cal else 'UNAVAILABLE','calibration_source':'learned_yolo_pitch_baseline' if cal else 'none','calibration_mode':mode,'calibration_confidence':cal['confidence'] if cal else None,'entities':entities,'ball':ball,'metadata':{'experimental_cv41':True,'source_video_sha256':video_hash,'broadcast_segment_id':sid,'scene_category':seg.get('scene_category','UNKNOWN'),'tracking_suitability':suitability,'scene_review_status':seg.get('scene_review_status','UNREVIEWED'),'calibration_accuracy_status':'NOT_INDEPENDENTLY_VERIFIED','calibration_anchor_frames':cal['anchor_frames'] if cal else None,'shot_local_interpolation_max_gap_frames':MAX_ANCHOR_GAP,'missing_calibration_policy':'coordinates remain null; no player/ball position interpolation','track_id_semantics':'raw upstream tracker IDs; not verified physical-player identities'}}
  rows.append(row)
 state_path=OUT/'continuous_game_state.jsonl'
 state_path.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows),encoding='utf-8')
 out_summary={'schema_version':'replay.cv41.shot-local-scenario.v1','status':'COMPLETE_WITH_UNKNOWN_INTERVALS','source':{'path':str(VIDEO.resolve()),'sha256':video_hash,'frames':frame_count,'fps':fps,'duration_seconds':frame_count/fps,'width':width,'height':height},'input_hashes':{'detections':sha(DETECTIONS),'tracks':sha(TRACKS),'track_attributes':sha(ATTRS),'direct_calibration_samples':sha(CALIBRATION),'broadcast_segments':sha(SEGMENTS)},'upstream_detection_run':{'backend':det_meta.get('backend'),'weights_sha256':det_meta.get('weights_sha256'),'processed_frames':det_meta.get('processed_frames'),'source_video_sha256':det_meta.get('source_video_sha256')},'counts':{'frames_preserved':len(rows),'timestamp_matches':frame_count,'segments':len(segs),'segment_boundaries_including_t0':len(cut_frames),'frames_by_tracking_suitability':dict(suitability_counts),'calibration_modes':dict(modes),'direct_calibration_anchors':direct_count,'bounded_same_segment_interpolated_calibrations':interpolated_count,'invalid_interpolated_calibrations_rejected':invalid_interpolation_count,'calibrated_player_positions':position_counts.get('PLAYER_POSITION_AVAILABLE',0),'player_position_unknown':position_counts.get('PLAYER_POSITION_UNKNOWN',0),'player_samples_observed':entity_observation_counts.get('OBSERVED',0),'player_samples_inferred_from_tracker':entity_observation_counts.get('INFERRED',0),'unmatched_track_detection_ids':len(mismatched_track_detection_ids)},'interpolation_policy':{'enabled_for_calibration_matrix_only':True,'max_successful_anchor_gap_frames':MAX_ANCHOR_GAP,'max_gap_seconds':MAX_ANCHOR_GAP/fps,'requires_same_segment_id':True,'requires_both_successful_direct_anchors':True,'extrapolation':False,'player_trajectory_interpolation':False,'cut_or_unknown_segment_crossing':False},'limitations':['CV40 scene/trackability categories are UNREVIEWED; the experiment preserves their warnings and does not treat them as ground truth.','Learned model confidence and line-alignment residual are not independently calibrated accuracy.','No independently annotated landmark/world-coordinate benchmark exists.','Raw track IDs and team clusters are not verified physical-player identities.','Observed vs tracker-predicted source states are preserved; predicted track coordinates are not ground truth.','Ball locations assume ground-plane projection and can be misleading in flight; this export retains source state and has no independent ball benchmark.'],'runtime_seconds':round(time.perf_counter()-started,3),'files':{'game_state':str(state_path.resolve()),'calibration_timeline':str((OUT/'calibration_timeline.jsonl').resolve())}}
 (OUT/'scenario_summary.json').write_text(json.dumps(out_summary,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'frames':len(rows),'duration_seconds':frame_count/fps,'calibration_modes':dict(modes),'calibrated_player_positions':position_counts.get('PLAYER_POSITION_AVAILABLE',0),'unknown_player_positions':position_counts.get('PLAYER_POSITION_UNKNOWN',0),'output':str(OUT)},indent=2))
 return 0
if __name__=='__main__': raise SystemExit(main())
