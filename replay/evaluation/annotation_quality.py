"""Schema and geometric quality checks for independent pitch annotations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


ALLOWED_CONFIDENCE = {"high", "medium", "low"}
ALLOWED_VISIBILITY = {"visible", "partially_occluded", "uncertain"}


def validate_annotation_frame(frame: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    width, height = int(source.get("width", 0)), int(source.get("height", 0))
    pitch = source.get("pitch_dimensions")
    if not pitch or pitch.get("length_m") is None or pitch.get("width_m") is None or not pitch.get("provenance"):
        errors.append("missing_pitch_metadata")
    if frame.get("frame_id") is None:
        errors.append("missing_frame_id")
    landmarks = frame.get("landmarks")
    if not isinstance(landmarks, list):
        errors.append("landmarks_not_a_list")
        landmarks = []
    ids = [str(item.get("landmark_id")) for item in landmarks]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        errors.append("duplicate_semantic_landmarks:" + ",".join(duplicates))
    image_points: list[list[float]] = []
    pitch_points: list[list[float]] = []
    half_length = float(pitch.get("length_m", 105.0)) / 2.0 if pitch else 52.5
    half_width = float(pitch.get("width_m", 68.0)) / 2.0 if pitch else 34.0
    required = ("source_id", "frame_id", "landmark_id", "image_x", "image_y", "pitch_x", "pitch_y",
                "coordinate_convention", "pitch_dimension_source", "annotation_confidence", "visibility", "provenance")
    for index, item in enumerate(landmarks):
        missing = [key for key in required if item.get(key) in (None, "")]
        if missing:
            errors.append(f"landmark_{index}_missing:" + ",".join(missing))
            continue
        try:
            x, y = float(item["image_x"]), float(item["image_y"])
            px, py = float(item["pitch_x"]), float(item["pitch_y"])
        except (TypeError, ValueError):
            errors.append(f"landmark_{index}_non_numeric_coordinates")
            continue
        if item["source_id"] != source.get("source_id"):
            errors.append(f"landmark_{index}_source_id_mismatch")
        if int(item["frame_id"]) != int(frame.get("frame_id", -1)):
            errors.append(f"landmark_{index}_frame_id_mismatch")
        if not (0.0 <= x < width and 0.0 <= y < height):
            errors.append(f"landmark_{index}_outside_image")
        if not (-half_length <= px <= half_length and -half_width <= py <= half_width):
            errors.append(f"landmark_{index}_pitch_coordinate_out_of_range")
        if item["annotation_confidence"] not in ALLOWED_CONFIDENCE:
            errors.append(f"landmark_{index}_invalid_confidence")
        if item["visibility"] not in ALLOWED_VISIBILITY:
            errors.append(f"landmark_{index}_invalid_visibility")
        image_points.append([x, y]); pitch_points.append([px, py])
    insufficient = bool(frame.get("insufficiently_observable"))
    if insufficient and not str(frame.get("insufficient_reason", "")).strip():
        warnings.append("insufficient_frame_missing_reason")
    if not insufficient and len(landmarks) < 4:
        warnings.append("fewer_than_four_landmarks")
    if len(pitch_points) >= 4:
        centered = np.asarray(pitch_points) - np.mean(pitch_points, axis=0)
        if np.linalg.matrix_rank(centered, tol=1e-6) < 2:
            warnings.append("collinear_pitch_landmarks")
    if len(image_points) >= 3 and width > 0 and height > 0:
        hull = cv2.convexHull(np.asarray(image_points, dtype=np.float32))
        fraction = float(cv2.contourArea(hull) / float(width * height))
        if fraction < 0.02:
            warnings.append("landmarks_concentrated_in_small_image_region")
    if frame.get("review", {}).get("status") == "validated":
        if not frame.get("review", {}).get("annotator"):
            errors.append("validated_frame_missing_annotator")
        if insufficient and landmarks:
            warnings.append("insufficient_frame_contains_landmarks")
        if not insufficient and len(landmarks) < 4:
            warnings.append("validated_frame_has_insufficient_geometric_diversity")
    return {"frame_id": frame.get("frame_id"), "valid": not errors, "errors": errors, "warnings": warnings,
            "landmark_count": len(landmarks), "insufficiently_observable": insufficient}


def validate_annotation_document(document: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    sources = {source["source_id"]: source for source in manifest.get("sources", [])}
    catalog = {item["landmark_id"]: item for item in manifest.get("landmark_catalog", [])}
    results = []
    if document.get("schema_version") not in {"replay.phase05.annotations.v1", "replay.phase06.annotations.v1"}:
        return {"valid": False, "errors": ["invalid_annotation_schema_version"], "frames": []}
    videos = document.get("videos")
    if not isinstance(videos, list):
        return {"valid": False, "errors": ["videos_not_a_list"], "frames": []}
    document_errors: list[str] = []
    duplicate_sources = sorted({video.get("source_id") for video in videos if sum(row.get("source_id") == video.get("source_id") for row in videos) > 1})
    if duplicate_sources:
        document_errors.append("duplicate_video_sources:" + ",".join(str(value) for value in duplicate_sources))
    missing_sources = sorted(set(sources) - {video.get("source_id") for video in videos})
    if missing_sources:
        document_errors.append("manifest_sources_missing_from_annotations:" + ",".join(missing_sources))
    for video in videos:
        source_id = video.get("source_id")
        source = sources.get(source_id)
        if source is None:
            results.append({"source_id": source_id, "valid": False, "errors": ["source_not_in_manifest"], "frames": []})
            continue
        frames = video.get("frames", [])
        frame_ids = [frame.get("frame_id") for frame in frames]
        duplicates = sorted({value for value in frame_ids if frame_ids.count(value) > 1})
        source_errors = (["duplicate_frame_ids:" + ",".join(str(value) for value in duplicates)] if duplicates else [])
        selected_ids = {row["frame_id"] for row in source.get("candidate_frames", [])}
        outside_queue = sorted({value for value in frame_ids if value not in selected_ids})
        if outside_queue:
            source_errors.append("frames_outside_annotation_queue:" + ",".join(str(value) for value in outside_queue))
        frame_results = []
        for frame in frames:
            frame_result = validate_annotation_frame(frame, source)
            for index, item in enumerate(frame.get("landmarks", [])):
                expected = catalog.get(item.get("landmark_id"))
                if expected is None:
                    frame_result["errors"].append(f"landmark_{index}_unknown_semantic_id")
                elif item.get("pitch_x") != expected.get("pitch_x") or item.get("pitch_y") != expected.get("pitch_y"):
                    frame_result["errors"].append(f"landmark_{index}_semantic_pitch_coordinate_mismatch")
                if item.get("coordinate_convention") != manifest.get("coordinate_convention", "replay.pitch.center.xy-m.v1"):
                    frame_result["errors"].append(f"landmark_{index}_coordinate_convention_mismatch")
                if item.get("pitch_dimension_source") != source.get("pitch_dimensions", {}).get("provenance"):
                    frame_result["errors"].append(f"landmark_{index}_pitch_dimension_source_mismatch")
            frame_result["valid"] = not frame_result["errors"]
            frame_results.append(frame_result)
        results.append({"source_id": source_id, "valid": not source_errors and all(row["valid"] for row in frame_results), "errors": source_errors, "frames": frame_results})
    error_count = len(document_errors) + sum(len(frame["errors"]) for source in results for frame in source.get("frames", [])) + sum(len(source["errors"]) for source in results)
    warning_count = sum(len(frame["warnings"]) for source in results for frame in source.get("frames", []))
    selected_frame_count = sum(len(source.get("candidate_frames", [])) for source in sources.values())
    annotation_frame_count = sum(len(video.get("frames", [])) for video in videos)
    validated_frame_count = sum(
        frame.get("review", {}).get("status") == "validated" for video in videos for frame in video.get("frames", [])
    )
    insufficient_frame_count = sum(
        bool(frame.get("insufficiently_observable")) for video in videos for frame in video.get("frames", [])
    )
    return {"schema_version": "replay.phase06.annotation-qc.v1", "valid": error_count == 0,
            "complete": selected_frame_count > 0 and validated_frame_count == selected_frame_count,
            "error_count": error_count, "warning_count": warning_count,
            "coverage": {"selected_frames": selected_frame_count, "annotation_frames": annotation_frame_count,
                         "validated_frames": validated_frame_count, "insufficiently_observable_frames": insufficient_frame_count},
            "errors": document_errors, "sources": results}
