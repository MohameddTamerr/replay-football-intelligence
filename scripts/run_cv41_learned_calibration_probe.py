from __future__ import annotations
import hashlib, json, platform, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import cv2, numpy as np
from replay.calibration.backends.learned_pitch_calibrator import LearnedPitchCalibrator
from replay.calibration.sequence_runner import CalibrationSequenceRunner
from replay.data.video_reader import VideoReader

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 video=ROOT/'data/test/known_true_replay.mp4'
 manifest=ROOT/'outputs/validation/cv40/stage_b/run_002/known_true_replay/cv40_segment_manifest.jsonl'
 out=ROOT/'outputs/validation/cv41/learned_known_true_replay_2hz'
 segment_rows=[json.loads(x) for x in manifest.read_text(encoding='utf-8').splitlines() if x.strip()]
 video_hash=sha(video)
 if {x.get('source_video_sha256') for x in segment_rows}!={video_hash}: raise ValueError('source hash mismatch')
 calibrator=LearnedPitchCalibrator(device='cpu')
 available,reason=calibrator.check_availability()
 if not available: raise RuntimeError(reason)
 t=time.perf_counter()
 with VideoReader(video) as reader:
  fps=reader.fps; n=reader.frame_count
  results,metrics=CalibrationSequenceRunner(calibrator).calibrate_video(reader,target_fps=2.0,interpolate_missing=False)
 runtime=time.perf_counter()-t
 out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for r in results:
  d=r.model_dump(mode='json')
  fid=int(r.frame_id)
  seg=next((x for x in segment_rows if int(x['start_frame'])<=fid<=int(x['end_frame'])),None)
  d['tracking_suitability']=seg.get('tracking_suitability','UNKNOWN') if seg else 'UNKNOWN'
  d['scene_category']=seg.get('scene_category','UNKNOWN') if seg else 'UNKNOWN'
  d['source_video_sha256']=video_hash
  rows.append(d)
 (out/'direct_calibration_samples.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows),encoding='utf-8')
 groups={}
 for label in sorted({r['tracking_suitability'] for r in rows}):
  subset=[r for r in rows if r['tracking_suitability']==label]
  groups[label]={'attempted':len(subset),'estimated':sum(bool(x['success']) for x in subset),'failed':sum(not bool(x['success']) for x in subset)}
 payload={
  'schema_version':'replay.cv41.learned-direct-calibration-probe.v1',
  'source':{'path':str(video.resolve()),'sha256':video_hash,'frames':n,'fps':fps,'duration_seconds':n/fps,'width':640,'height':360},
  'method':{'backend':calibrator.backend_name,'model_version':'YOLOv8x Pose, 32 football pitch keypoints','weights_sha256':sha(ROOT/'models/calibration/yolo_pitch_detection.pt'),'device':calibrator.device,'sampling_hz':2.0,'temporal_interpolation':False,'cross_cut_propagation':False,'segment_manifest_sha256':sha(manifest),'implementation_sha256':{'calibrator':sha(ROOT/'replay/calibration/backends/learned_pitch_calibrator.py'),'sequence_runner':sha(ROOT/'replay/calibration/sequence_runner.py'),'worker':sha(ROOT/'external/pitch_calibration_worker.py')},'environment':{'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,'worker_python':str(calibrator.calib_python_path)}},
  'counts':{'attempted':len(rows),'estimated':sum(bool(x['success']) for x in rows),'failed':sum(not bool(x['success']) for x in rows),'by_tracking_suitability':groups},
  'metrics':metrics,'wall_runtime_seconds':runtime,
  'claim_boundary':'Direct sampled solutions only. Structural acceptance and line-alignment checks do not establish independent world-coordinate accuracy. Outputs in UNKNOWN scenes are audit-only and not reconstruction-eligible.'}
 (out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'source':video.name,'samples':len(rows),'estimated':payload['counts']['estimated'],'by_suitability':groups,'runtime_seconds':round(runtime,2)},indent=2))
 return 0
if __name__=='__main__': raise SystemExit(main())
