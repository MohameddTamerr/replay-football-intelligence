"""Subprocess worker for running EasyOCR on player jersey crops in isolated environment.

Baseline B: Applies precision back-torso number ROI extraction, bilateral denoising,
CLAHE contrast enhancement, and unsharp sharpening prior to text recognition.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Any, Dict, List
import cv2
import numpy as np

try:
    import easyocr
except ImportError:
    print("ERROR: easyocr not installed in this environment", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EasyOCR Subprocess Worker for Jersey Numbers")
    parser.add_argument("--batch-json", type=str, required=True, help="Path to input JSON with crops metadata")
    parser.add_argument("--output-json", type=str, required=True, help="Path to output JSON with OCR results")
    parser.add_argument("--gpu", action="store_true", default=True, help="Use GPU acceleration")
    return parser.parse_args()


def extract_and_enhance_roi(crop_bgr: np.ndarray) -> np.ndarray:
    """Isolate back-torso number region and apply bilateral denoising + CLAHE + unsharp sharpening."""
    h, w = crop_bgr.shape[:2]
    # Precision upper/mid-back region where jersey number is centered
    y1 = max(0, int(round(h * 0.14)))
    y2 = min(h, int(round(h * 0.65)))
    x1 = max(0, int(round(w * 0.16)))
    x2 = min(w, int(round(w * 0.84)))

    roi = crop_bgr[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 12 or roi.shape[1] < 10:
        roi = crop_bgr

    # 1. Bilateral filter: removes compression/fabric noise while preserving crisp digit stroke edges
    denoised = cv2.bilateralFilter(roi, 5, 40, 40)

    # 2. CLAHE on L channel: enhances luminance contrast between jersey fabric and printed digits
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_enh = clahe.apply(l)
    lab_enh = cv2.merge([l_enh, a, b])
    enhanced = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    # 3. Unsharp mask: sharpens blurred digit strokes
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    unsharp = cv2.addWeighted(enhanced, 1.35, gaussian, -0.35, 0)

    # 4. Upscale by 3x with cubic interpolation
    th, tw = unsharp.shape[:2]
    scale = max(2.5, min(4.0, 160.0 / max(1.0, float(th))))
    scaled = cv2.resize(unsharp, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return scaled


def process_crop(crop_bgr: np.ndarray, reader: easyocr.Reader) -> List[Dict[str, Any]]:
    """Process crop with precision back-torso ROI and enhanced contrast."""
    enhanced_roi = extract_and_enhance_roi(crop_bgr)
    detections: List[Dict[str, Any]] = []

    # 1. Run EasyOCR on enhanced back-torso ROI with strict text thresholds
    out = reader.readtext(
        enhanced_roi,
        allowlist="0123456789",
        text_threshold=0.35,
        low_text=0.25,
        link_threshold=0.25,
        detail=1,
    )
    for bbox, text, conf in out:
        clean = text.strip()
        if clean:
            box_pts = [[int(round(float(p[0]))), int(round(float(p[1])))] for p in bbox]
            xs = [p[0] for p in box_pts]
            ys = [p[1] for p in box_pts]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
            aspect = float(bw) / max(1.0, float(bh))
            # Football single digits typically have aspect ratio W/H in [0.25, 0.65].
            # Aspect ratio > 0.72 indicates multiple digit-like regions side-by-side.
            estimated_regions = 2 if aspect > 0.72 else 1
            rec_digits = sum(1 for c in clean if c.isdigit())
            partial_warn = bool(estimated_regions > rec_digits and rec_digits > 0)
            detections.append({
                "text": clean,
                "confidence": float(conf),
                "source": "enhanced_roi",
                "bbox": box_pts,
                "bbox_aspect": round(aspect, 3),
                "digit_region_count": estimated_regions,
                "recognized_digit_count": rec_digits,
                "partial_digit_warning": partial_warn,
            })

    # 2. If allowlist did not detect anything, try general mode to catch slight character distortions
    if not detections:
        out_gen = reader.readtext(
            enhanced_roi,
            text_threshold=0.35,
            low_text=0.25,
            link_threshold=0.25,
            detail=1,
        )
        for bbox, text, conf in out_gen:
            clean = text.strip()
            if clean:
                box_pts = [[int(round(float(p[0]))), int(round(float(p[1])))] for p in bbox]
                xs = [p[0] for p in box_pts]
                ys = [p[1] for p in box_pts]
                bw = max(xs) - min(xs)
                bh = max(ys) - min(ys)
                aspect = float(bw) / max(1.0, float(bh))
                estimated_regions = 2 if aspect > 0.72 else 1
                rec_digits = sum(1 for c in clean if c.isdigit())
                partial_warn = bool(estimated_regions > rec_digits and rec_digits > 0)
                detections.append({
                    "text": clean,
                    "confidence": float(conf) * 0.80,  # Penalty for non-allowlist mode
                    "source": "general_roi",
                    "bbox": box_pts,
                    "bbox_aspect": round(aspect, 3),
                    "digit_region_count": estimated_regions,
                    "recognized_digit_count": rec_digits,
                    "partial_digit_warning": partial_warn,
                })

    return detections


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.batch_json):
        print(f"ERROR: Input batch JSON {args.batch_json} not found", file=sys.stderr)
        sys.exit(1)

    with open(args.batch_json, "r", encoding="utf-8") as f:
        batch_items = json.load(f)

    reader = easyocr.Reader(["en"], gpu=args.gpu, verbose=False)
    results: List[Dict[str, Any]] = []

    for item in batch_items:
        crop_path = item["crop_path"]
        track_id = item["track_id"]
        frame_id = item["frame_id"]

        if not os.path.exists(crop_path):
            results.append({
                "track_id": track_id,
                "frame_id": frame_id,
                "crop_path": crop_path,
                "raw_text": "",
                "confidence": 0.0,
                "digit_region_count": 0,
                "recognized_digit_count": 0,
                "partial_digit_warning": False,
                "ocr_bbox": [],
                "detections": [],
            })
            continue

        img_bgr = cv2.imread(crop_path)
        if img_bgr is None or img_bgr.size == 0:
            results.append({
                "track_id": track_id,
                "frame_id": frame_id,
                "crop_path": crop_path,
                "raw_text": "",
                "confidence": 0.0,
                "digit_region_count": 0,
                "recognized_digit_count": 0,
                "partial_digit_warning": False,
                "ocr_bbox": [],
                "detections": [],
            })
            continue

        detections = process_crop(img_bgr, reader)
        best_text = ""
        best_conf = 0.0
        best_det = None
        for d in detections:
            if d["confidence"] > best_conf:
                best_conf = d["confidence"]
                best_text = d["text"]
                best_det = d

        digit_reg_cnt = best_det.get("digit_region_count", 0) if best_det else 0
        rec_digit_cnt = best_det.get("recognized_digit_count", 0) if best_det else 0
        partial_warn = best_det.get("partial_digit_warning", False) if best_det else False
        ocr_bbox = best_det.get("bbox", []) if best_det else []

        results.append({
            "track_id": track_id,
            "frame_id": frame_id,
            "crop_path": crop_path,
            "raw_text": best_text,
            "confidence": best_conf,
            "digit_region_count": digit_reg_cnt,
            "recognized_digit_count": rec_digit_cnt,
            "partial_digit_warning": partial_warn,
            "ocr_bbox": ocr_bbox,
            "detections": detections,
        })

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Processed {len(results)} crops successfully.")


if __name__ == "__main__":
    main()
