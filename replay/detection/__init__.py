"""Detection module and abstract interfaces."""

from replay.detection.base import BaseDetector
from replay.detection.yolo_detector import FootballYOLODetector, parse_detections_jsonl
from replay.detection.runner import DetectionRunner

__all__ = [
    "BaseDetector",
    "FootballYOLODetector",
    "DetectionRunner",
    "parse_detections_jsonl",
]
