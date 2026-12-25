from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import cv2, numpy as np
from replay.calibration.visualizer import draw_pitch_overlay
from replay.schemas.calibration import CalibrationResult

def main():
 source=ROOT/'data/test/known_true_replay.mp4'
 base=ROOT/'outputs/validation/cv41/learned_known_true_replay_2hz'
 rows=[json.loads(x) for x in (base/'direct_calibration_samples.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
 valid=[i for i,x in enumerate(rows) if x.get('success')]
 failed=[i for i,x in enumerate(rows) if not x.get('success')]
 chosen=list(dict.fromkeys((valid[0] if valid else None,valid[len(valid)//2] if valid else None,valid[-1] if valid else None,failed[0] if failed else None,failed[len(failed)//2] if failed else None)))
 chosen=[i for i in chosen if i is not None]
 out=base/'overlays';out.mkdir(parents=True,exist_ok=True);tiles=[]
 for i in chosen:
  row=rows[i]; fid=int(row['frame_id']); cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,fid);ok,frame=cap.read();cap.release()
  if not ok: continue
  result=CalibrationResult.model_validate({k:v for k,v in row.items() if k in CalibrationResult.model_fields})
  canvas=draw_pitch_overlay(frame,result)
  label=f"frame {fid} | {row['timestamp_ms']} ms | {row.get('tracking_suitability')} | {'DIRECT ESTIMATE - NOT GT' if result.success else 'NO VALID CALIBRATION'}"
  cv2.putText(canvas,label[:120],(12,canvas.shape[0]-18),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2,cv2.LINE_AA)
  cv2.imwrite(str(out/f"frame_{fid:05d}_{'valid' if result.success else 'no_calibration'}.jpg"),canvas)
  tiles.append(cv2.resize(canvas,(640,360)))
 if tiles:
  cols=2; sheet=np.zeros((((len(tiles)+1)//2)*360,cols*640,3),np.uint8)
  for i,tile in enumerate(tiles): sheet[(i//2)*360:(i//2+1)*360,(i%2)*640:(i%2+1)*640]=tile
  cv2.imwrite(str(out/'contact_sheet.jpg'),sheet)
 return 0
if __name__=='__main__': raise SystemExit(main())
