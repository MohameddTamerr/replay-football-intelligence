"""Render matched-frame calibration overlays without using reference annotations."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cv-baseline-v1"))
from runner import load
from replay.calibration.geometry_verification import MARKINGS
from replay.calibration.shot_local_orientation import project
from replay.gamestate.reconstructor import GameStateReconstructor


if __name__ == "__main__":
    runs = HERE / "runs"
    original = HERE.parent / "cv-baseline-v1/runs/pilot-001"
    phase2 = HERE.parent / "calibration-repair-v1/runs"
    split = load(HERE / "split.json")
    out = runs / "overlays"
    out.mkdir(exist_ok=True)
    for clip in split["development"] + split["locked"]:
        paths = runs / "candidate-with-prior"
        checks = load(paths / f"{clip}.verification.json")["direct_checks"]
        base = (original if (original/clip).exists() else phase2/"holdout-base") if clip in split["development"] else runs/"input"
        previous = (phase2 / ("fresh-holdout" if clip == "SNGS-027" else "release-calibration")) if clip in split["development"] else runs/"phase2a"
        if not (previous / (clip+".json")).exists() and clip in split["locked"]:
            raise FileNotFoundError(previous / (clip+".json"))
        path = base / clip
        videos = cv2.VideoCapture(str(path / "source.avi"))
        n = int(videos.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = videos.get(cv2.CAP_PROP_FPS)
        source_labels = ("Frozen baseline", "Phase 2A", "Phase 2B")
        paths = [path/"outputs/validation/stage_02/calibration.json", previous/(clip+".json"), paths/(clip+".json")]
        indexes = [GameStateReconstructor().load_calibration_index(p, n, fps) for p in paths]
        accepted = [item for item in checks if item["abstention"] is None]
        refused = [item for item in checks if item["abstention"]]
        frames = []
        if accepted:
            frames.append(("accepted", max(accepted, key=lambda i: i["geometry_score"])["frame_id"]))
        if refused:
            frames.append(("unknown", min(refused,key=lambda i: abs(i["frame_id"]-n/2))["frame_id"]))
        if clip == "SNGS-027":
            frames.append(("audited", 468))
        for category, frame in frames:
            videos.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = videos.read()
            if not ok:
                raise ValueError(f"Could not read {clip} frame {frame}")
            panels = []
            for panel, index in zip(source_labels, indexes):
                rendered = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
                matrix = index[frame]["homography_i2p"]
                if matrix is not None:
                    scale = np.diag([640/image.shape[1],360/image.shape[0],1.])
                    for name, points, _ in MARKINGS:
                        xy = project(scale @ np.linalg.inv(matrix), points)
                        if np.isfinite(xy).all() and np.abs(xy).max() < 50000:
                            color = (220, 130, 70) if name == "goal_line_left" else (45, 90, 255) if name == "goal_line_right" else (50, 220, 220)
                            cv2.polylines(rendered,[np.rint(xy).astype(np.int32)],False,color,2,cv2.LINE_AA)
                cv2.rectangle(rendered,(0,0),(640,34),(20,24,24),-1)
                text = f"{panel} | {clip} frame {frame+1}" + (" | UNKNOWN" if matrix is None else "")
                cv2.putText(rendered,text,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
                panels.append(rendered)
            assert cv2.imwrite(str(out/f"{clip}-{category}-{frame+1:06d}.jpg"), np.hstack(panels))
        videos.release()
