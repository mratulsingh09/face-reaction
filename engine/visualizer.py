"""Visualization and HUD rendering for facial expression recognition."""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from engine.classifier import EmotionResult
from engine.detector import FaceDetection
from engine.tracker import TrackedFace


def draw_corner_rect(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 15,
):
    """Draw a bounding box with accented modern corner brackets."""
    x, y, w, h = bbox
    corner_len = min(corner_len, w // 3, h // 3)

    # Base subtle rectangle
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    # Top-Left
    cv2.line(img, (x, y), (x + corner_len, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + corner_len), color, thickness, cv2.LINE_AA)
    # Top-Right
    cv2.line(img, (x + w, y), (x + w - corner_len, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + w, y), (x + w, y + corner_len), color, thickness, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(img, (x, y + h), (x + corner_len, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + h), (x, y + h - corner_len), color, thickness, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(img, (x + w, y + h), (x + w - corner_len, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + w, y + h), (x + w, y + h - corner_len), color, thickness, cv2.LINE_AA)


def draw_face_annotations(
    frame: np.ndarray,
    tracked_face: TrackedFace,
    emotion: Optional[EmotionResult],
    show_landmarks: bool = True,
):
    """Draw bounding box, emotion pill badge, and landmarks on a face."""
    x, y, w, h = tracked_face.detection.bbox
    color = emotion.color_bgr if emotion else (200, 200, 200)

    # Draw box
    draw_corner_rect(frame, (x, y, w, h), color, thickness=2, corner_len=18)

    # Draw landmarks
    if show_landmarks and tracked_face.detection.landmarks:
        for idx, (lx, ly) in enumerate(tracked_face.detection.landmarks):
            dot_color = (0, 255, 255) if idx < 2 else (0, 200, 255)
            cv2.circle(frame, (lx, ly), 3, dot_color, -1, cv2.LINE_AA)

    # Emotion Badge
    if emotion:
        label_text = f"#{tracked_face.track_id} {emotion.label}: {int(emotion.confidence * 100)}%"
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.55
        font_thick = 1

        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thick)
        badge_y = max(y - 8, text_h + 10)
        badge_x = x

        # Translucent pill background
        pad = 6
        x1, y1 = badge_x, badge_y - text_h - pad
        x2, y2 = badge_x + text_w + pad * 2, badge_y + pad

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(
            frame,
            label_text,
            (x1 + pad, badge_y - 2),
            font,
            font_scale,
            color,
            font_thick,
            cv2.LINE_AA,
        )


def draw_telemetry_bar(
    frame: np.ndarray,
    fps: float,
    num_faces: int,
    model_name: str,
    latency_ms: float,
):
    """Draw top status bar with FPS, face count, active model, and latency."""
    h, w = frame.shape[:2]
    bar_height = 36

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), (15, 15, 18), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Bottom line for bar
    cv2.line(frame, (0, bar_height), (w, bar_height), (40, 40, 45), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    font_thick = 1

    # FPS with color code
    fps_color = (60, 230, 60) if fps >= 25 else ((60, 200, 255) if fps >= 15 else (60, 60, 240))
    fps_str = f"FPS: {fps:4.1f}"
    cv2.putText(frame, fps_str, (14, 23), font, font_scale, fps_color, font_thick, cv2.LINE_AA)

    # Latency
    lat_str = f"Lat: {latency_ms:4.1f}ms"
    cv2.putText(frame, lat_str, (120, 23), font, font_scale, (180, 180, 180), font_thick, cv2.LINE_AA)

    # Faces
    face_str = f"Faces: {num_faces}"
    cv2.putText(frame, face_str, (240, 23), font, font_scale, (240, 200, 70), font_thick, cv2.LINE_AA)

    # Active model
    model_str = f"Model: {model_name}"
    cv2.putText(frame, model_str, (340, 23), font, font_scale, (220, 220, 220), font_thick, cv2.LINE_AA)

    # Key shortcuts reminder
    keys_str = "[M] Switch Model  [L] Landmarks  [H] HUD  [S] Save  [Q] Quit"
    (kw, _), _ = cv2.getTextSize(keys_str, font, font_scale, font_thick)
    if w - kw - 15 > 480:
        cv2.putText(frame, keys_str, (w - kw - 15, 23), font, font_scale, (130, 130, 130), font_thick, cv2.LINE_AA)


def draw_hud_panel(
    frame: np.ndarray,
    emotion: EmotionResult,
    panel_width: int = 220,
):
    """Draw side probability distribution panel with bar charts."""
    if emotion is None or not emotion.probabilities:
        return

    h, w = frame.shape[:2]
    num_classes = len(emotion.probabilities)
    row_height = 24
    header_height = 36
    panel_height = header_height + (num_classes * row_height) + 12

    x0 = w - panel_width - 15
    y0 = 50

    if y0 + panel_height > h:
        y0 = max(10, h - panel_height - 10)

    # Translucent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_width, y0 + panel_height), (12, 12, 16), -1)
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_width, y0 + panel_height), (60, 60, 75), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Header
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        frame,
        "EMOTION SPECTRUM",
        (x0 + 12, y0 + 24),
        font,
        0.45,
        (230, 230, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (x0 + 10, y0 + 32), (x0 + panel_width - 10, y0 + 32), (50, 50, 60), 1)

    # Bar rows
    bar_x = x0 + 82
    max_bar_w = panel_width - 128
    y_curr = y0 + 52

    for cls_name, prob in sorted(emotion.probabilities.items(), key=lambda x: x[1], reverse=True):
        is_top = (cls_name == emotion.label)
        color = emotion.color_bgr if is_top else (100, 100, 120)
        text_color = (255, 255, 255) if is_top else (170, 170, 170)

        # Class label
        label_disp = cls_name[:8]
        cv2.putText(frame, label_disp, (x0 + 12, y_curr), font, 0.38, text_color, 1, cv2.LINE_AA)

        # Bar track background
        cv2.rectangle(
            frame,
            (bar_x, y_curr - 8),
            (bar_x + max_bar_w, y_curr),
            (30, 30, 38),
            -1,
        )

        # Active fill bar
        fill_w = max(1, int(prob * max_bar_w))
        cv2.rectangle(
            frame,
            (bar_x, y_curr - 8),
            (bar_x + fill_w, y_curr),
            color,
            -1,
        )

        # Percentage text
        pct_text = f"{int(prob * 100)}%"
        cv2.putText(
            frame,
            pct_text,
            (bar_x + max_bar_w + 6, y_curr),
            font,
            0.35,
            text_color,
            1,
            cv2.LINE_AA,
        )

        y_curr += row_height
