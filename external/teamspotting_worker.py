"""Standalone worker script executing Team Ball Action Spotting in isolated environment.

Runs under external/replay-teamspotting environment (Python 3.11 with CUDA PyTorch and timm).
Loads official T-DEED checkpoint and produces:
1. True unthresholded raw model score matrix (raw_model_scores.npz)
2. Exported candidates above sensitivity threshold (candidate_predictions_ge_0p02.jsonl)
3. Provenance metadata with accurate environment documentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("teamspotting_worker")


def get_file_sha256(path: str) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_environment_provenance() -> Dict[str, Any]:
    """Inspect environment isolation and record truthful NTFS junction details."""
    env_dir = os.path.abspath("external/replay-teamspotting")
    import stat
    try:
        s = os.lstat(env_dir)
        tag = getattr(s, "st_reparse_tag", 0)
        is_junc_attr = hasattr(os.path, "isjunction") and os.path.isjunction(env_dir)
        is_mount_point = tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        if is_junc_attr or is_mount_point or os.path.islink(env_dir):
            is_junction = True
            target = os.readlink(env_dir)
            if target.startswith("\\\\?\\"):
                target = target[4:]
            physical_target = os.path.abspath(target)
    except Exception as e:
        logger.warning(f"Could not inspect junction status: {e}")

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    vram_mb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        if cuda_available
        else 0.0
    )

    return {
        "isolation_path": env_dir,
        "junction_shared_environment": is_junction,
        "physical_environment_target": physical_target,
        "description": "shared isolated CUDA environment with replay-det" if is_junction else "dedicated virtualenv",
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if hasattr(torch.version, "cuda") else None,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_mb": round(vram_mb, 2),
    }


def check_availability(checkpoint_path: str, device: str = "cuda") -> Dict[str, Any]:
    """Inspect environment, PyTorch CUDA capability, and weights file integrity."""
    ckpt_path = os.path.abspath(checkpoint_path)
    weights_exist = os.path.exists(ckpt_path)
    sha256 = get_file_sha256(ckpt_path) if weights_exist else None

    env_prov = get_environment_provenance()
    resolved_device = "cuda" if (device == "cuda" and env_prov["cuda_available"]) else "cpu"

    return {
        "available": weights_exist,
        "checkpoint_path": ckpt_path,
        "checkpoint_exists": weights_exist,
        "checkpoint_sha256": sha256,
        "resolved_device": resolved_device,
        "environment_provenance": env_prov,
    }


def load_tdeed_model(checkpoint_path: str, config_path: str, device: str = "cuda") -> Any:
    """Load T-DEED model architecture and weights."""
    tdeed_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "tdeed"))
    if tdeed_root not in sys.path:
        sys.path.insert(0, tdeed_root)

    from model.model import TDEEDModel

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    args = argparse.Namespace(**cfg)
    if hasattr(args, "crop_dim") and args.crop_dim is not None and args.crop_dim <= 0:
        args.crop_dim = None

    model = TDEEDModel(device=device, args=args)
    # The official checkpoint uses joint training heads [13, 18]
    model._model.update_pred_head([13, 18])
    if device == "cpu":
        model._model._pred_fine = model._model._pred_fine.to("cpu")

    state_dict = torch.load(checkpoint_path, map_location=device)
    model._model.load_state_dict(state_dict)
    model._model.eval()
    logger.info(f"Loaded T-DEED model successfully on {device}")
    return model, cfg


def run_inference(
    video_path: str,
    checkpoint_path: str,
    config_path: str,
    class_file: str,
    output_raw_npz: str,
    output_candidates: str,
    output_raw_legacy: Optional[str] = None,
    output_meta: Optional[str] = None,
    device: str = "cuda",
    candidate_threshold: float = 0.02,
    stride: int = 2,
    clip_len: int = 100,
    step: int = 25,
) -> Dict[str, Any]:
    """Execute full video inference and emit both TRUE RAW scores (.npz) and candidates."""
    t_start = time.time()

    resolved_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    if resolved_device == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))
        except Exception:
            pass

    # 1. Load class definitions
    with open(class_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    if len(class_names) != 12:
        raise ValueError(
            f"Taxonomy error: Expected exactly 12 classes for SoccerNetBall, got {len(class_names)}"
        )

    # Map class index to action and team side
    idx_to_action_team: Dict[int, tuple[str, str]] = {}
    for i, name in enumerate(class_names):
        idx_to_action_team[(i * 2) + 1] = (name, "LEFT")
        idx_to_action_team[(i * 2) + 2] = (name, "RIGHT")

    # 2. Load model
    model, cfg = load_tdeed_model(checkpoint_path, config_path, device=resolved_device)

    # 3. Read video frames
    t_read_start = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / fps

    logger.info(
        f"Processing video: {video_path} ({total_frames} frames, {fps:.1f} FPS, {duration_s:.2f}s, {width}x{height})"
    )

    # Model expected input resolution is 796x448
    target_w, target_h = 796, 448
    frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (target_w, target_h))
        frames.append(frame_resized)
    cap.release()

    read_runtime = time.time() - t_read_start
    logger.info(f"Read and preprocessed {len(frames)} frames in {read_runtime:.2f}s")

    # 4. Temporal downsampling with stride
    sampled_frames = frames[::stride]
    num_sampled = len(sampled_frames)
    logger.info(f"Sampled frames (stride={stride}): {num_sampled}")

    # Build overlapping clips
    clips: List[List[np.ndarray]] = []
    starts: List[int] = []
    for s in range(0, max(1, num_sampled - clip_len + 1), step):
        clip = sampled_frames[s : s + clip_len]
        clips.append(clip)
        starts.append(s)

    if starts and starts[-1] + clip_len < num_sampled:
        clips.append(sampled_frames[-clip_len:])
        starts.append(num_sampled - clip_len)
    elif not starts:
        # Video is shorter than clip_len: pad
        pad_count = clip_len - num_sampled
        padded = list(sampled_frames) + [sampled_frames[-1]] * pad_count
        clips.append(padded)
        starts.append(0)

    # 5. Run model inference and accumulate raw arrays
    t_infer_start = time.time()
    num_classes_total = 25  # 1 background + 12*2 classes
    accumulated_preds = np.zeros((num_sampled, num_classes_total), dtype=np.float32)
    accumulated_displ = np.zeros((num_sampled,), dtype=np.float32)
    accumulated_team = np.zeros((num_sampled,), dtype=np.float32)
    support = np.zeros((num_sampled), dtype=np.int32)

    with torch.no_grad():
        for clip, s_idx in zip(clips, starts):
            tensor = torch.from_numpy(np.array(clip)).permute(0, 3, 1, 2).float().unsqueeze(0)
            if tensor.device != model.device:
                tensor = tensor.to(model.device)

            predDict, _ = model._model(tensor, inference=True)
            _, pred = model.predict(tensor)  # fully decoded probabilities (1, clip_len, 25)

            pred_scores = pred[0]
            e_idx = min(s_idx + clip_len, num_sampled)
            valid_len = e_idx - s_idx

            accumulated_preds[s_idx:e_idx, :] += pred_scores[:valid_len, :]

            if "displ_feat" in predDict:
                displ_np = predDict["displ_feat"][0].cpu().numpy()
                accumulated_displ[s_idx:e_idx] += displ_np[:valid_len]

            if "team_feat" in predDict:
                team_np = torch.sigmoid(predDict["team_feat"][0]).cpu().numpy()
                accumulated_team[s_idx:e_idx] += team_np[:valid_len]

            support[s_idx:e_idx] += (pred_scores[:valid_len, :].sum(axis=1) != 0).astype(int)

    # Normalize by support count
    valid_support = np.maximum(support, 1)
    accumulated_preds /= valid_support[:, None]
    accumulated_displ /= valid_support
    accumulated_team /= valid_support

    infer_runtime = time.time() - t_infer_start
    inference_fps = total_frames / infer_runtime if infer_runtime > 0 else 0.0

    peak_vram_mb = 0.0
    if resolved_device == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)

    logger.info(
        f"Inference finished: {infer_runtime:.2f}s ({inference_fps:.1f} video FPS, peak VRAM: {peak_vram_mb:.1f} MB)"
    )

    # =========================================================================
    # 6. SAVE TRUE RAW UNTHRESHOLDED MODEL SCORES (Requirement 1)
    # =========================================================================
    t_post_start = time.time()
    ckpt_hash = get_file_sha256(checkpoint_path)

    os.makedirs(os.path.dirname(os.path.abspath(output_raw_npz)), exist_ok=True)
    model_time_indices = np.arange(num_sampled, dtype=np.int32)
    original_frame_ids = np.array([t_idx * stride for t_idx in range(num_sampled)], dtype=np.int32)
    original_timestamps_ms = np.array(
        [int(round((f_id / fps) * 1000.0)) for f_id in original_frame_ids], dtype=np.int64
    )

    np.savez_compressed(
        output_raw_npz,
        model_time_indices=model_time_indices,
        original_frame_ids=original_frame_ids,
        original_timestamps_ms=original_timestamps_ms,
        action_scores=accumulated_preds,  # Full [375, 25] score matrix
        support=support,
        raw_displ_feat=accumulated_displ,
        raw_team_feat=accumulated_team,
        class_names=np.array(["BACKGROUND"] + class_names),
        stride=np.int32(stride),
        fps=np.float32(fps),
    )
    raw_npz_hash = get_file_sha256(output_raw_npz)
    logger.info(f"Saved TRUE RAW model scores to {output_raw_npz} (SHA-256: {raw_npz_hash[:16]}...)")

    # =========================================================================
    # 7. EXTRACT CANDIDATES ABOVE SENSITIVITY THRESHOLD (Requirement 2)
    # =========================================================================
    os.makedirs(os.path.dirname(os.path.abspath(output_candidates)), exist_ok=True)
    candidates: List[Dict[str, Any]] = []

    cand_counter = 0
    with open(output_candidates, "w", encoding="utf-8") as out_f:
        for t_idx in range(num_sampled):
            orig_frame_id = int(original_frame_ids[t_idx])
            orig_timestamp_ms = int(original_timestamps_ms[t_idx])
            model_time_s = orig_timestamp_ms / 1000.0

            # Scan action classes (skip background class 0)
            for c_idx in range(1, num_classes_total):
                score = float(accumulated_preds[t_idx, c_idx])
                if score >= candidate_threshold:
                    action_name, side = idx_to_action_team[c_idx]
                    cand_counter += 1
                    cand_id = f"cand_{cand_counter:05d}"
                    canonical_name = action_name.replace(" ", "_")

                    cand_dict = {
                        "candidate_id": cand_id,
                        "model_time_s": round(model_time_s, 4),
                        "original_frame_id": orig_frame_id,
                        "original_timestamp_ms": orig_timestamp_ms,
                        "raw_action_class": action_name,
                        "canonical_action_class": canonical_name,
                        "action_score": round(score, 6),
                        "raw_team_side": side,
                        "raw_team_score": round(score, 6),
                        "backend": "T-DEED",
                        "checkpoint_hash": ckpt_hash,
                        "metadata": {
                            "model_time_index": t_idx,
                            "stride": stride,
                            "clip_stride": step,
                            "model_class_index": c_idx,
                            "candidate_export_threshold": candidate_threshold,
                        },
                    }
                    candidates.append(cand_dict)
                    out_f.write(json.dumps(cand_dict) + "\n")

    # Also write to legacy path if specified
    if output_raw_legacy and output_raw_legacy != output_candidates:
        os.makedirs(os.path.dirname(os.path.abspath(output_raw_legacy)), exist_ok=True)
        with open(output_raw_legacy, "w", encoding="utf-8") as out_legacy:
            for c in candidates:
                out_legacy.write(json.dumps(c) + "\n")

    post_runtime = time.time() - t_post_start
    total_runtime = time.time() - t_start

    env_prov = get_environment_provenance()

    meta_info = {
        "status": "SUCCESS",
        "task_family": "TEAM_BALL_ACTION_SPOTTING",
        "backend": "T-DEED",
        "pinned_repo_url": "https://github.com/SoccerNet/sn-teamspotting",
        "pinned_commit": "091fed2fc35c33f7489f3596958a2fe385e37d65",
        "repo_license": "GPL-3.0",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": ckpt_hash,
        "input_video": video_path,
        "input_video_frames": total_frames,
        "input_video_fps": fps,
        "input_video_duration_s": duration_s,
        "raw_model_scores": {
            "path": output_raw_npz,
            "sha256": raw_npz_hash,
            "shape": list(accumulated_preds.shape),
            "unthresholded": True,
        },
        "candidates": {
            "path": output_candidates,
            "candidate_count": len(candidates),
            "candidate_export_threshold": candidate_threshold,
        },
        "preprocessing": {
            "target_resolution": [target_w, target_h],
            "sample_fps": fps,
            "stride": stride,
            "clip_len": clip_len,
            "step": step,
            "normalization": "imagenet_mean_std",
            "augmentation_disabled": True,
        },
        "environment": env_prov,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "runtime_breakdown_s": {
            "read_preprocess_s": round(read_runtime, 3),
            "inference_s": round(infer_runtime, 3),
            "postprocessing_s": round(post_runtime, 3),
            "total_s": round(total_runtime, 3),
        },
        "inference_fps": round(inference_fps, 2),
    }

    if output_meta:
        os.makedirs(os.path.dirname(os.path.abspath(output_meta)), exist_ok=True)
        with open(output_meta, "w", encoding="utf-8") as f:
            json.dump(meta_info, f, indent=2)

    logger.info(
        f"Worker finished. Emitted TRUE RAW scores to {output_raw_npz} and {len(candidates)} candidates (>= {candidate_threshold}) to {output_candidates}."
    )
    return meta_info


def main():
    parser = argparse.ArgumentParser(description="RE:PLAY Stage 7 Team Spotting Worker")
    parser.add_argument("--check", action="store_true", help="Check environment and exit")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--checkpoint", type=str, default="models/actions/SoccerNetTeamBall_baseline.pt")
    parser.add_argument("--config", type=str, default="external/tdeed/config/SoccerNetBall/SoccerNetBall_baseline.json")
    parser.add_argument("--class_file", type=str, default="external/tdeed/data/soccernetball/class.txt")
    parser.add_argument("--output_raw_npz", type=str, default="outputs/sample_match/actions/raw_model_scores.npz")
    parser.add_argument("--output_candidates", type=str, default="outputs/sample_match/actions/candidate_predictions_ge_0p02.jsonl")
    parser.add_argument("--output_raw", type=str, default="outputs/sample_match/actions/raw_action_predictions.jsonl")
    parser.add_argument("--output_meta", type=str, default="outputs/sample_match/actions/worker_meta.json")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--clip_len", type=int, default=100)
    parser.add_argument("--step", type=int, default=25)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    if args.check:
        info = check_availability(args.checkpoint, device=args.device)
        print(json.dumps(info, indent=2))
        return

    if not args.video:
        parser.error("--video is required when not in --check mode")

    res = run_inference(
        video_path=args.video,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        class_file=args.class_file,
        output_raw_npz=args.output_raw_npz,
        output_candidates=args.output_candidates,
        output_raw_legacy=args.output_raw,
        output_meta=args.output_meta,
        device=args.device,
        candidate_threshold=args.threshold,
        stride=args.stride,
        clip_len=args.clip_len,
        step=args.step,
    )
    print(json.dumps({
        "status": "SUCCESS",
        "raw_model_scores": res["raw_model_scores"]["path"],
        "candidate_count": res["candidates"]["candidate_count"],
    }))


if __name__ == "__main__":
    main()
