"""Football-specific YOLO detection backend communicating with isolated replay-det environment."""

from __future__ import annotations
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from replay.core.exceptions import ReplayError
from replay.detection.base import BaseDetector
from replay.schemas.common import EntityRole, PixelBoundingBox
from replay.schemas.perception import DetectionItem

logger = logging.getLogger(__name__)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


class FootballYOLODetector(BaseDetector):
    """Football entity detector leveraging fine-tuned Ultralytics YOLO models.
    
    Operates in an isolated subprocess boundary (external/replay-det) with CUDA acceleration,
    ensuring replay-main is never contaminated with heavy GPU/CUDA driver libraries.
    """

    CLASS_MAPPING = {
        "ball": ("ball", EntityRole.BALL, "ball"),
        "goalkeeper": ("goalkeeper", EntityRole.GOALKEEPER, "goalkeeper"),
        "player": ("player", EntityRole.PLAYER, "player"),
        "referee": ("referee", EntityRole.REFEREE, "referee"),
        "person": ("sports_person", EntityRole.UNKNOWN, "unknown"),
        "sports ball": ("ball", EntityRole.BALL, "ball"),
    }

    def __init__(
        self,
        backend_name: str = "FootballYOLODetector",
        python_path: Optional[Path | str] = None,
        worker_script_path: Optional[Path | str] = None,
        weights_path: Optional[Path | str] = None,
        device: str = "cuda",
        conf_person: float = 0.25,
        conf_ball: float = 0.15,
        conf_debug_ball: float = 0.05,
        iou_threshold: float = 0.65,
        imgsz: int = 1280,
    ):
        super().__init__(backend_name=backend_name)
        self.python_path = Path(
            python_path or (WORKSPACE_ROOT / "external" / "replay-det" / "Scripts" / "python.exe")
        ).resolve()
        self.worker_script = Path(
            worker_script_path or (WORKSPACE_ROOT / "external" / "detection_worker.py")
        ).resolve()
        self.weights_path = Path(
            weights_path or (WORKSPACE_ROOT / "models" / "detection" / "yolo_football_player_detection.pt")
        ).resolve()
        self.device = device
        self.conf_person = conf_person
        self.conf_ball = conf_ball
        self.conf_debug_ball = conf_debug_ball
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.is_loaded = False

    def check_availability(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify python interpreter, worker script, model weights, and CUDA acceleration."""
        if not self.python_path.exists():
            return False, f"Detector python interpreter not found at {self.python_path}", {}
        if not self.worker_script.exists():
            return False, f"Detection worker script not found at {self.worker_script}", {}
        if not self.weights_path.exists():
            return False, f"Model weights not found at {self.weights_path}", {}

        cmd = [
            str(self.python_path),
            str(self.worker_script),
            "--check-availability",
            "--weights-path",
            str(self.weights_path),
            "--device",
            self.device,
        ]

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                return False, f"Availability check failed (code {res.returncode}): {res.stderr}", {}
            info = json.loads(res.stdout.strip())
            return info.get("available", False), "OK", info
        except Exception as e:
            return False, f"Failed to execute availability check: {e}", {}

    def check_worker_available(self) -> Dict[str, Any]:
        """Convenience method returning dict with status and metadata."""
        ok, reason, info = self.check_availability()
        if not ok:
            info["available"] = False
            info["error"] = reason
        info.setdefault("backend", self.backend_name)
        info.setdefault("model_architecture", "Ultralytics YOLO11m")
        info.setdefault("weights_file", self.weights_path.name)
        info.setdefault("device", self.device)
        return info

    def load_model(self, weights_path: Optional[str] = None, device: str = "cuda") -> None:
        """Verify model weights and confirm readiness."""
        if weights_path:
            self.weights_path = Path(weights_path).resolve()
        self.device = device
        available, reason, _ = self.check_availability()
        if not available:
            raise ReplayError(f"Cannot load detector backend: {reason}")
        self.is_loaded = True

    def unload_model(self) -> None:
        """Release detector state."""
        self.is_loaded = False

    def detect_frame(self, frame: Any, frame_id: int = 0) -> List[DetectionItem]:
        """Detect entities on a single in-memory frame by temporary export."""
        import tempfile
        import cv2

        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = Path(tmp_dir) / "frame.jpg"
            out_jsonl = Path(tmp_dir) / "output.jsonl"

            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if hasattr(frame, "shape") else frame
            cv2.imwrite(str(img_path), bgr)

            # Invoke worker for single image using a dummy short video or extract
            cmd = [
                str(self.python_path),
                "-c",
                (
                    f"import json, cv2, torch; from ultralytics import YOLO; "
                    f"model = YOLO(r'{self.weights_path}'); "
                    f"frame = cv2.imread(r'{img_path}'); "
                    f"h, w = frame.shape[:2]; "
                    f"res = model.predict(frame, device='{self.device}', imgsz={self.imgsz}, "
                    f"conf={min(self.conf_person, self.conf_ball)}, iou={self.iou_threshold}, verbose=False)[0]; "
                    f"out = []; names = model.names; "
                    f"boxes = res.boxes; "
                    f"idx = 0;\n"
                    f"if boxes is not None:\n"
                    f"  for b in boxes:\n"
                    f"    cid = int(b.cls.item()); conf = float(b.conf.item());\n"
                    f"    xy = b.xyxy.cpu().numpy()[0].tolist();\n"
                    f"    cname = names.get(cid, str(cid));\n"
                    f"    if (cname == 'ball' and conf >= {self.conf_ball}) or (cname != 'ball' and conf >= {self.conf_person}):\n"
                    f"      idx += 1;\n"
                    f"      out.append({{'detection_id': f'f{frame_id:05d}_d{{idx:02d}}', 'class': cname, 'conf': conf, 'xyxy': xy}});\n"
                    f"print(json.dumps(out))"
                ),
            ]
            run_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if run_res.returncode != 0:
                raise ReplayError(f"Single frame detection failed: {run_res.stderr}")

            detections_data = json.loads(run_res.stdout.strip())
            items = []
            for d in detections_data:
                xy = d["xyxy"]
                c_name = d["class"]
                norm_class, role_enum, role_hint = self.CLASS_MAPPING.get(
                    c_name, ("unknown", EntityRole.UNKNOWN, "unknown")
                )
                bbox = PixelBoundingBox(
                    x1=max(0.0, float(xy[0])),
                    y1=max(0.0, float(xy[1])),
                    x2=max(0.0, float(xy[2])),
                    y2=max(0.0, float(xy[3])),
                    confidence=float(d["conf"]),
                )
                items.append(
                    DetectionItem(
                        detection_id=d["detection_id"],
                        frame_id=frame_id,
                        timestamp_ms=0,
                        class_name=norm_class,
                        role_hint=role_hint,
                        bbox=bbox,
                        confidence=float(d["conf"]),
                        backend=self.backend_name,
                        role=role_enum,
                    )
                )
            return items

    def detect_video(
        self,
        video_path: Path | str,
        output_jsonl_path: Path | str,
        run_meta_path: Optional[Path | str] = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
    ) -> Dict[str, Any]:
        """Execute full video detection via isolated subprocess and return metadata."""
        v_path = Path(video_path).resolve()
        out_jsonl = Path(output_jsonl_path).resolve()
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(self.python_path),
            str(self.worker_script),
            "--video-path",
            str(v_path),
            "--weights-path",
            str(self.weights_path),
            "--output-jsonl",
            str(out_jsonl),
            "--device",
            self.device,
            "--imgsz",
            str(self.imgsz),
            "--conf-person",
            str(self.conf_person),
            "--conf-ball",
            str(self.conf_ball),
            "--conf-debug-ball",
            str(self.conf_debug_ball),
            "--iou",
            str(self.iou_threshold),
            "--start-frame",
            str(start_frame),
            "--step",
            str(step),
        ]
        if end_frame is not None:
            cmd.extend(["--end-frame", str(end_frame)])
        if run_meta_path:
            cmd.extend(["--run-meta-path", str(Path(run_meta_path).resolve())])

        logger.info(f"Running video detection command via {self.python_path.name}...")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise ReplayError(f"Video detection subprocess failed (exit code {proc.returncode}):\n{proc.stderr}")

        # The last line of stdout is JSON metadata
        lines = [line.strip() for line in proc.stdout.strip().split("\n") if line.strip()]
        last_line = lines[-1] if lines else "{}"
        try:
            run_metadata = json.loads(last_line)
        except Exception as e:
            logger.warning(f"Could not parse run metadata from stdout: {e}. Output was: {last_line}")
            run_metadata = {}

        return run_metadata


def parse_detections_jsonl(jsonl_path: Path | str) -> Dict[int, List[DetectionItem]]:
    """Parse canonical detections.jsonl artifact into structured DetectionItem objects mapped by frame_id."""
    path = Path(jsonl_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Detections JSONL not found: {path}")

    results_by_frame: Dict[int, List[DetectionItem]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            f_id = record["frame_id"]
            ts = record["timestamp_ms"]
            detections_list: List[DetectionItem] = []

            for det in record.get("detections", []):
                bbox_dict = det["bbox"]
                bbox = PixelBoundingBox(
                    x1=bbox_dict["x1"],
                    y1=bbox_dict["y1"],
                    x2=bbox_dict["x2"],
                    y2=bbox_dict["y2"],
                    confidence=bbox_dict.get("confidence", det["confidence"]),
                )
                item = DetectionItem(
                    detection_id=det["detection_id"],
                    frame_id=f_id,
                    timestamp_ms=ts,
                    class_name=det["class_name"],
                    role_hint=det.get("role_hint"),
                    bbox=bbox,
                    confidence=det["confidence"],
                    backend=det.get("backend", "unknown"),
                    role=EntityRole(det.get("role", "unknown")) if det.get("role") in EntityRole._value2member_map_ else EntityRole.UNKNOWN,
                    metadata=det.get("metadata", {}),
                )
                detections_list.append(item)

            results_by_frame[f_id] = detections_list

    return results_by_frame


def make_frame_local_id(frame_id: int, det_index: int) -> str:
    """Generate canonical frame-local unique detection ID (NOT a track ID).
    
    Format: f{frame_id:06d}_d{det_index:02d}
    Example: frame 250, detection 1 -> 'f000250_d01'
    """
    return f"f{frame_id:06d}_d{det_index:02d}"


def canonical_class_name(raw_name: str) -> str:
    """Map raw detector prediction label to RE:PLAY canonical entity class name."""
    mapping = {
        "ball": "ball",
        "sports ball": "ball",
        "player": "player",
        "goalkeeper": "goalkeeper",
        "referee": "referee",
        "person": "sports_person",
        "sports_person": "sports_person",
        "other_person": "other_person",
    }
    return mapping.get(str(raw_name).strip().lower(), "unknown")


def restore_coordinates(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    inference_w: int,
    inference_h: int,
    orig_w: int,
    orig_h: int,
) -> List[float]:
    """Restore bounding box coordinates from letterboxed inference resolution back to original source pixels.
    
    Ultralytics letterbox pads equally on top/bottom or left/right.
    """
    gain = min(inference_w / orig_w, inference_h / orig_h)
    pad_x = (inference_w - orig_w * gain) / 2.0
    pad_y = (inference_h - orig_h * gain) / 2.0

    rx1 = (x1 - pad_x) / gain
    ry1 = (y1 - pad_y) / gain
    rx2 = (x2 - pad_x) / gain
    ry2 = (y2 - pad_y) / gain

    # Clamp to original source pixel boundaries
    cx1 = max(0.0, min(float(orig_w), rx1))
    cy1 = max(0.0, min(float(orig_h), ry1))
    cx2 = max(0.0, min(float(orig_w), rx2))
    cy2 = max(0.0, min(float(orig_h), ry2))

    return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]


def apply_nms(
    boxes: List[List[float]],
    scores: List[float],
    iou_threshold: float = 0.65,
) -> List[int]:
    """Pure-Python Non-Maximum Suppression (NMS) for bounding boxes [x1, y1, x2, y2]."""
    if not boxes or len(boxes) == 0:
        return []

    b_arr = np.array(boxes, dtype=np.float32)
    s_arr = np.array(scores, dtype=np.float32)

    x1 = b_arr[:, 0]
    y1 = b_arr[:, 1]
    x2 = b_arr[:, 2]
    y2 = b_arr[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = s_arr.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(1e-7, union)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep

