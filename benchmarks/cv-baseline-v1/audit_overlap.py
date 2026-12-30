"""Screen official pilot frames for near-duplicates of earlier local audit footage."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from runner import HERE, digest, load, save


def fingerprint(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    band = cv2.dct(small.astype(np.float32))[:8, :8].reshape(-1)[1:]
    difference = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return band > np.median(band), (difference[:, 1:] > difference[:, :-1]).reshape(-1)


def video_sample(video):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    i = 0
    samples = []
    try:
        while capture.grab():
            if i % max(1, round(fps)) == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {i} in {video}")
                samples.append((i, *fingerprint(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))
            i += 1
    finally:
        capture.release()
    return samples


def audit(dataset, videos):
    config = load(HERE / "config.json")
    reference = {video.name: video_sample(video) for video in videos}
    if len(reference) != len(videos) or any(not samples for samples in reference.values()):
        raise ValueError("Each audited local video needs a unique name and readable frames")
    results = {}
    for clip in config["pilot"]:
        sequence = dataset / "valid" / clip
        labels = load(sequence / "Labels-GameState.json")
        info = labels["info"]
        rows = labels["images"][::int(info["frame_rate"])]
        fingerprints = []
        for row in rows:
            path = sequence / info["im_dir"] / row["file_name"]
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(path)
            fingerprints.append((row["image_id"], *fingerprint(image)))
        result = {}
        for video, entries in reference.items():
            candidates = []
            best = None
            for image_id, first, second in fingerprints:
                for frame, left, right in entries:
                    d1 = int(np.count_nonzero(left != first))
                    d2 = int(np.count_nonzero(right != second))
                    comparison = (d1+d2, d1, d2, image_id, frame)
                    if best is None or comparison < best:
                        best = comparison
                    if d1 <= 6 and d2 <= 6:
                        candidates.append(comparison)
            def as_row(comparison):
                return dict(zip(("combined", "dct_hamming", "gradient_hamming", "image_id", "local_frame"), comparison))
            result[video] = {"best_match": as_row(best), "candidates": [as_row(row) for row in sorted(candidates)]}
        results[clip] = result
    return {"sample_interval": "approximately one second", "threshold_hamming_each": 6,
            "limitations": "Only sampled local audit videos; no exhaustive temporal or pretraining duplicate claim.",
            "local_inputs": {video.name: {"samples": len(reference[video.name]), "sha256": digest(video)} for video in videos},
            "pilot": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh overlap result file")
    save(args.output, audit(args.dataset, args.videos))
