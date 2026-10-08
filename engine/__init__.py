"""Facial Expression Recognition Engine."""

from engine.detector import FaceDetector, FaceDetection
from engine.classifier import EmotionClassifier, EmotionResult
from engine.tracker import FaceTracker, TrackedFace
from engine.visualizer import (
    draw_corner_rect,
    draw_face_annotations,
    draw_telemetry_bar,
    draw_hud_panel,
)

__all__ = [
    "FaceDetector",
    "FaceDetection",
    "EmotionClassifier",
    "EmotionResult",
    "FaceTracker",
    "TrackedFace",
    "draw_corner_rect",
    "draw_face_annotations",
    "draw_telemetry_bar",
    "draw_hud_panel",
]
