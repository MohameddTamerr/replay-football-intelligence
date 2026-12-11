"""Review-state management that keeps AI suggestions separate from ground truth."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALLOWED_DECISIONS = {"accepted", "corrected", "rejected"}


class SuggestionReviewStore:
    def __init__(self, suggestions_path: Path | str, review_path: Path | str):
        self.suggestions_path = Path(suggestions_path)
        self.review_path = Path(review_path)
        self.suggestions = json.loads(self.suggestions_path.read_text(encoding="utf-8"))
        if self.review_path.exists():
            self.review = json.loads(self.review_path.read_text(encoding="utf-8"))
        else:
            self.review = {"schema_version": "replay.phase07.suggestion-review.v1",
                           "suggestions_path": str(self.suggestions_path.resolve()), "decisions": []}
        self._validate_suggestions()

    def _validate_suggestions(self) -> None:
        if self.suggestions.get("schema_version") != "replay.phase07.landmark-suggestions.v1":
            raise ValueError("unsupported suggestion schema")
        for frame in self.suggestions.get("frames", []):
            ids = [item.get("suggestion_id") for item in frame.get("suggestions", [])]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate suggestions in frame {frame.get('frame_id')}")

    def decisions_for_frame(self, source_id: str, frame_id: int) -> dict[str, dict[str, Any]]:
        return {item["suggestion_id"]: item for item in self.review.get("decisions", [])
                if item.get("source_id") == source_id and int(item.get("frame_id", -1)) == int(frame_id)}

    def pending_for_frame(self, source_id: str, frame_id: int, threshold: float = 0.0) -> list[dict[str, Any]]:
        decisions = self.decisions_for_frame(source_id, frame_id)
        frame = next((item for item in self.suggestions.get("frames", []) if int(item["frame_id"]) == int(frame_id)), None)
        if frame is None:
            return []
        return [dict(item, review_status=decisions.get(item["suggestion_id"], {}).get("decision", "pending"))
                for item in frame.get("suggestions", [])
                if float(item.get("confidence", 0.0)) >= threshold and item["suggestion_id"] not in decisions]

    def record(self, source_id: str, frame_id: int, suggestion: dict[str, Any], decision: str,
               annotator: str, inspected: bool, corrected_xy: tuple[float, float] | None = None) -> dict[str, Any]:
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"invalid decision: {decision}")
        if not inspected or not annotator.strip():
            raise ValueError("an identified human reviewer must explicitly confirm inspection")
        if decision == "corrected" and corrected_xy is None:
            raise ValueError("corrected decision requires corrected coordinates")
        record = {"source_id": source_id, "frame_id": int(frame_id), "suggestion_id": suggestion["suggestion_id"],
                  "landmark_id": suggestion["landmark_id"], "decision": decision, "annotator": annotator.strip(),
                  "inspected": True, "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "original_image_x": suggestion["image_x"], "original_image_y": suggestion["image_y"],
                  "model": suggestion["model"], "model_sha256": suggestion.get("model_sha256"),
                  "raw_model_score": suggestion["confidence"], "raw_score_kind": suggestion.get("score_kind")}
        if corrected_xy is not None:
            record.update({"corrected_image_x": round(float(corrected_xy[0]), 3),
                           "corrected_image_y": round(float(corrected_xy[1]), 3)})
        decisions = self.review.setdefault("decisions", [])
        old = next((index for index, item in enumerate(decisions)
                    if item.get("source_id") == source_id and int(item.get("frame_id", -1)) == int(frame_id)
                    and item.get("suggestion_id") == suggestion["suggestion_id"]), None)
        if old is None: decisions.append(record)
        else: decisions[old] = record
        self.save(); return record

    def final_annotation(self, decision: dict[str, Any], manifest: dict[str, Any], source: dict[str, Any],
                         confidence: str, visibility: str, shot_id: str | None) -> dict[str, Any] | None:
        if decision["decision"] == "rejected":
            return None
        catalog = {item["landmark_id"]: item for item in manifest["landmark_catalog"]}
        spec = catalog[decision["landmark_id"]]
        corrected = decision["decision"] == "corrected"
        x = decision.get("corrected_image_x", decision["original_image_x"])
        y = decision.get("corrected_image_y", decision["original_image_y"])
        return {"source_id": source["source_id"], "frame_id": decision["frame_id"], "shot_id": shot_id,
                "landmark_id": decision["landmark_id"], "image_x": x, "image_y": y,
                "pitch_x": spec["pitch_x"], "pitch_y": spec["pitch_y"],
                "coordinate_convention": manifest.get("coordinate_convention", "replay.pitch.center.xy-m.v1"),
                "pitch_dimension_source": source.get("pitch_dimensions", {}).get("provenance"),
                "annotation_confidence": confidence, "visibility": visibility,
                "provenance": {"method": "ai_assisted_corrected" if corrected else "ai_assisted_accepted",
                               "annotator": decision["annotator"], "tool": "phase05_annotation_tool",
                               "prediction_visible": True, "human_inspected": True,
                               "suggestion_id": decision["suggestion_id"], "model": decision["model"],
                               "model_sha256": decision.get("model_sha256"),
                               "raw_model_score": decision["raw_model_score"],
                               "raw_score_kind": decision.get("raw_score_kind")}}

    def progress(self, annotations: dict[str, Any]) -> dict[str, int]:
        generated = sum(len(frame.get("suggestions", [])) for frame in self.suggestions.get("frames", []))
        decisions = self.review.get("decisions", [])
        return {"suggestions_generated": generated,
                "suggestions_accepted": sum(item.get("decision") == "accepted" for item in decisions),
                "suggestions_corrected": sum(item.get("decision") == "corrected" for item in decisions),
                "suggestions_rejected": sum(item.get("decision") == "rejected" for item in decisions),
                "frames_validated": sum(frame.get("review", {}).get("status") == "validated"
                                        for video in annotations.get("videos", []) for frame in video.get("frames", []))}

    def save(self) -> None:
        self.review_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.review_path.with_suffix(self.review_path.suffix + ".tmp")
        temp.write_text(json.dumps(self.review, indent=2), encoding="utf-8"); temp.replace(self.review_path)
