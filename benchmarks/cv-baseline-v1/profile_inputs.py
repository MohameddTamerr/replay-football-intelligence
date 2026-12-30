"""Verify official frame order and characterize the fixed validation sequences."""
import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from runner import digest, load, save
from scoring import image_box, iou


def verify_packets(sequence, video, labels):
    images = sorted(labels["images"], key=lambda row: int(Path(row["file_name"]).stem))
    info = labels["info"]
    packet_data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_entries", "packet=pts_time,data_hash", "-show_data_hash", "sha256",
         "-of", "csv=p=0", str(video)], text=True
    )
    packets = list(csv.reader(packet_data.splitlines()))
    if len(packets) != len(images):
        raise ValueError("Packet count differs from labeled images")
    for i, (row, (timestamp, packet_hash)) in enumerate(zip(images, packets)):
        source = sequence / info["im_dir"] / row["file_name"]
        if packet_hash.lower() != f"sha256:{digest(source)}":
            raise ValueError(f"Packet hash does not match official JPEG at source frame {i}")
        if abs(float(timestamp) - i / info["frame_rate"]) > 1e-6:
            raise ValueError(f"Packet timestamp mismatch at source frame {i}")
    return {"sha256_verified_jpeg_packets": len(packets),
            "first_image_id": images[0]["image_id"], "last_image_id": images[-1]["image_id"],
            "time_range_s": [float(packets[0][0]), float(packets[-1][0])]}


def profile(sequence):
    labels = load(sequence / "Labels-GameState.json")
    info = labels["info"]
    images_dir = sequence / info["im_dir"]
    targets = defaultdict(list)
    for box in labels["annotations"]:
        if box.get("attributes", {}).get("role") in {"player", "referee", "goalkeeper", "other"} and box.get("bbox_image"):
            targets[box["image_id"]].append(image_box(box["bbox_image"]))
    orb = cv2.ORB_create(nfeatures=600)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    moves, heights, overlap = [], [], []
    previous = None
    cv2.setRNGSeed(0)
    for row in labels["images"][::int(info["frame_rate"])]:
        boxes = targets[row["image_id"]]
        heights.extend(box[3] for box in boxes)
        if boxes:
            eye = iou(boxes, boxes)
            np.fill_diagonal(eye, 0)
            overlap.extend(np.max(eye, axis=1) >= 0.15)
        gray = cv2.imread(str(images_dir / row["file_name"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(row["file_name"])
        gray = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x, y, w, h in boxes:
            cv2.rectangle(mask, (int(x / 4), int(y / 4)), (int((x + w) / 4), int((y + h) / 4)), 0, -1)
        keypoints, descriptors = orb.detectAndCompute(gray, mask)
        if previous is not None and descriptors is not None:
            old_keypoints, old = previous
            pairs = matcher.knnMatch(old, descriptors, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            if len(good) >= 12:
                a = np.float32([old_keypoints[m.queryIdx].pt for m in good])
                b = np.float32([keypoints[m.trainIdx].pt for m in good])
                matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC)
                if matrix is not None and int(inliers.sum()) >= 10:
                    grid = np.array([[120, 65, 1], [360, 65, 1], [240, 135, 1], [120, 205, 1], [360, 205, 1]])
                    moves.append(float(4 * np.median(np.linalg.norm(grid @ matrix.T - grid[:, :2], axis=1))))
        previous = (keypoints, descriptors) if descriptors is not None else None
    return {
        "game_id": info["game_id"], "anchor_action": info["action_class"], "match_time": info["game_time_start"],
        "median_human_height_px_at_1hz": float(np.median(heights)) if heights else None,
        "human_box_overlap_fraction_at_1hz_iou15": float(np.mean(overlap)) if overlap else None,
        "camera_motion_proxy_p90_px_per_second": float(np.percentile(moves, 90)) if moves else None,
        "camera_motion_proxy_valid_pairs": len(moves),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh profile output file")
    save(args.output, {name: profile(args.dataset / "valid" / name) for name in load(Path(__file__).with_name("config.json"))["pilot"]})
