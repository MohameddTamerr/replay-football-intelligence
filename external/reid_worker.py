"""Standalone ReID worker script running inside replay-track environment.

Extracts appearance feature embeddings (OSNet MSMT17 or MobileNet-V3) and kit color descriptors
for player bounding box crops using PyTorch + CUDA.
Saves extracted vectors to a compressed NPZ cache indexed by detection_id.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import torchvision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("reid_worker")


def get_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_kit_descriptor(crop_rgb: np.ndarray) -> np.ndarray:
    """Extract a 32-bin normalized HSV color histogram from the torso region."""
    if crop_rgb is None or crop_rgb.size == 0 or crop_rgb.shape[0] < 10 or crop_rgb.shape[1] < 6:
        return np.zeros(32, dtype=np.float32)

    h, w = crop_rgb.shape[:2]
    y1 = int(round(h * 0.15))
    y2 = int(round(h * 0.65))
    x1 = int(round(w * 0.15))
    x2 = int(round(w * 0.85))

    torso = crop_rgb[y1:y2, x1:x2]
    if torso.size == 0:
        torso = crop_rgb

    hsv = cv2.cvtColor(torso, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()

    h_norm = h_hist / max(1e-6, float(np.sum(h_hist)))
    s_norm = s_hist / max(1e-6, float(np.sum(s_hist)))
    v_norm = v_hist / max(1e-6, float(np.sum(v_hist)))

    desc = np.concatenate([h_norm, s_norm, v_norm]).astype(np.float32)
    return desc / max(1e-6, float(np.sum(desc)))


class ReIDModel(torch.nn.Module):
    """Appearance embedding model supporting specialized OSNet or MobileNet-V3 Small."""

    def __init__(self, weights_path: Optional[str] = None, model_family: str = "osnet"):
        super().__init__()
        self.model_family = model_family
        if model_family == "osnet":
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from osnet import osnet_x0_25
            self.model = osnet_x0_25(num_classes=4101, pretrained=False)
            if weights_path and Path(weights_path).exists():
                state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
                self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()
        else:
            base = torchvision.models.mobilenet_v3_small()
            if weights_path and Path(weights_path).exists():
                state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
                base.load_state_dict(state_dict)
            self.features = base.features
            self.avgpool = base.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_family == "osnet":
            feats = self.model(x)
            return torch.nn.functional.normalize(feats, p=2, dim=1)
        else:
            feats = self.features(x)
            pooled = self.avgpool(feats).flatten(1)
            return torch.nn.functional.normalize(pooled, p=2, dim=1)


def extract_embeddings_for_video(
    video_path: str,
    detections_jsonl: str,
    output_cache_npz: str,
    weights_path: Optional[str] = None,
    model_family: str = "osnet",
    device: str = "cuda",
    batch_size: int = 32,
    crop_size: tuple[int, int] = (256, 128),  # (H, W)
) -> Dict[str, Any]:
    """Extract ReID appearance vectors and kit descriptors for all human detections."""
    v_path = Path(video_path).resolve()
    det_path = Path(detections_jsonl).resolve()
    out_cache = Path(output_cache_npz).resolve()
    out_cache.parent.mkdir(parents=True, exist_ok=True)

    cuda_available = torch.cuda.is_available()
    resolved_device = "cuda" if (device == "cuda" and cuda_available) else "cpu"
    logger.info(f"Initializing ReID model ({model_family}) on {resolved_device}...")

    model = ReIDModel(weights_path=weights_path, model_family=model_family).to(resolved_device)
    model.eval()

    frames_dets: Dict[int, List[Dict[str, Any]]] = {}
    total_dets = 0
    with open(det_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            f_id = rec["frame_id"]
            human_dets = []
            for d in rec.get("detections", []):
                if d.get("class_name") != "ball":
                    human_dets.append(d)
                    total_dets += 1
            if human_dets:
                frames_dets[f_id] = human_dets

    logger.info(f"Loaded {total_dets} human detections across {len(frames_dets)} frames to embed.")

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {v_path}")

    mean = torch.tensor([0.485, 0.456, 0.406], device=resolved_device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=resolved_device).view(1, 3, 1, 1)

    detection_ids: List[str] = []
    embedding_arrays: List[np.ndarray] = []
    kit_arrays: List[np.ndarray] = []

    current_idx = 0
    t_start = time.time()
    batch_tensors: List[torch.Tensor] = []
    batch_ids: List[str] = []

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if current_idx in frames_dets:
                h_img, w_img = frame.shape[:2]
                dets = frames_dets[current_idx]

                for d in dets:
                    bbox = d["bbox"]
                    x1 = int(round(max(0, min(w_img - 1, bbox["x1"]))))
                    y1 = int(round(max(0, min(h_img - 1, bbox["y1"]))))
                    x2 = int(round(max(x1 + 1, min(w_img, bbox["x2"]))))
                    y2 = int(round(max(y1 + 1, min(h_img, bbox["y2"]))))

                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    # Resize to (256, 128)
                    resized = cv2.resize(crop, (crop_size[1], crop_size[0]))
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

                    # Extract kit color descriptor (32-dim)
                    kit_desc = extract_kit_descriptor(rgb)
                    kit_arrays.append(kit_desc)

                    # Tensor representation
                    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
                    batch_tensors.append(tensor)
                    batch_ids.append(str(d["detection_id"]))

                    if len(batch_tensors) >= batch_size:
                        b_stack = torch.stack(batch_tensors).to(resolved_device)
                        b_norm = (b_stack - mean) / std
                        feats = model(b_norm).cpu().numpy()

                        detection_ids.extend(batch_ids)
                        embedding_arrays.append(feats)

                        batch_tensors = []
                        batch_ids = []

            current_idx += 1

        if batch_tensors:
            b_stack = torch.stack(batch_tensors).to(resolved_device)
            b_norm = (b_stack - mean) / std
            feats = model(b_norm).cpu().numpy()

            detection_ids.extend(batch_ids)
            embedding_arrays.append(feats)

    cap.release()

    total_time = time.time() - t_start
    target_dim = 512 if model_family == "osnet" else 576
    all_embeddings = np.concatenate(embedding_arrays, axis=0) if embedding_arrays else np.empty((0, target_dim), dtype=np.float32)
    all_kit = np.stack(kit_arrays, axis=0) if kit_arrays else np.empty((0, 32), dtype=np.float32)

    logger.info(f"Extracted {len(detection_ids)} embeddings in {total_time:.2f}s ({len(detection_ids)/max(0.01, total_time):.1f} crops/sec).")

    # Save to NPZ
    np.savez_compressed(
        str(out_cache),
        detection_ids=np.array(detection_ids, dtype=object),
        embeddings=all_embeddings,
        kit_descriptors=all_kit,
    )
    logger.info(f"Saved compressed ReID cache to {out_cache}")

    return {
        "cache_path": str(out_cache),
        "total_embeddings": len(detection_ids),
        "embedding_dim": int(all_embeddings.shape[1]) if len(all_embeddings) > 0 else target_dim,
        "runtime_seconds": round(total_time, 2),
        "device": resolved_device,
        "model_architecture": f"{'OSNet MSMT17 (512-dim)' if model_family == 'osnet' else 'MobileNet-V3 Small (576-dim)'}",
    }


def main():
    parser = argparse.ArgumentParser(description="RE:PLAY ReID Worker")
    parser.add_argument("--video-path", required=True, help="Input video file")
    parser.add_argument("--detections-jsonl", required=True, help="Input Stage 3 detections.jsonl")
    parser.add_argument("--output-cache", required=True, help="Output NPZ cache path")
    parser.add_argument("--weights-path", default=None, help="Model weights path")
    parser.add_argument("--model-family", default="osnet", choices=["osnet", "mobilenet"], help="Model family: osnet or mobilenet")
    parser.add_argument("--device", default="cuda", help="Execution device: cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=32, help="Crop batch size")
    args = parser.parse_args()

    meta = extract_embeddings_for_video(
        video_path=args.video_path,
        detections_jsonl=args.detections_jsonl,
        output_cache_npz=args.output_cache,
        weights_path=args.weights_path,
        model_family=args.model_family,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
