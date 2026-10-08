"""Facial emotion recognition classifier supporting FERPlus CNN & ViT Transformer ONNX models."""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort


EMOJI_MAP = {
    "Neutral": "😐",
    "Happiness": "😄",
    "Happy": "😄",
    "Surprise": "😲",
    "Sadness": "😢",
    "Sad": "😢",
    "Anger": "😡",
    "Angry": "😡",
    "Disgust": "🤢",
    "Fear": "😨",
    "Contempt": "😏",
}

# Standardized color scheme for OpenCV overlays (BGR format)
EMOTION_COLORS = {
    "Neutral": (180, 180, 180),    # Gray
    "Happiness": (50, 205, 50),    # Lime green
    "Happy": (50, 205, 50),
    "Surprise": (238, 238, 0),     # Cyan / Yellow
    "Sadness": (220, 140, 60),     # Steel blue
    "Sad": (220, 140, 60),
    "Anger": (50, 50, 240),        # Red
    "Angry": (50, 50, 240),
    "Disgust": (60, 160, 60),      # Dark green
    "Fear": (180, 60, 200),        # Purple
    "Contempt": (140, 180, 210),   # Light brown/khaki
}


@dataclass
class EmotionResult:
    label: str
    confidence: float
    emoji: str
    probabilities: Dict[str, float]
    color_bgr: Tuple[int, int, int]


class EmotionClassifier:
    """Unified Emotion Classifier supporting high-speed FERPlus CNN and high-precision ViT."""

    FERPLUS_CLASSES = [
        "Neutral",
        "Happiness",
        "Surprise",
        "Sadness",
        "Anger",
        "Disgust",
        "Fear",
        "Contempt",
    ]

    VIT_CLASSES = [
        "Anger",
        "Disgust",
        "Fear",
        "Happiness",
        "Neutral",
        "Sadness",
        "Surprise",
    ]

    def __init__(
        self,
        model_type: str = "ferplus",
        ferplus_path: str = "models/emotion-ferplus-8.onnx",
        vit_path: str = "models/vit-face-expression.onnx",
        ema_alpha: float = 0.65,
    ):
        self.ferplus_path = ferplus_path
        self.vit_path = vit_path
        self.ema_alpha = ema_alpha
        self.model_type = model_type.lower()

        # Cached sessions
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._load_session(self.model_type)

        # Temporal smoothing buffer: maps track_id (or 0) to previous probabilities
        self._prev_probs: Dict[int, Dict[str, float]] = {}

    def _load_session(self, mtype: str) -> ort.InferenceSession:
        if mtype in self._sessions:
            return self._sessions[mtype]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if mtype == "ferplus":
            if not os.path.exists(self.ferplus_path):
                raise FileNotFoundError(f"FERPlus model not found at {self.ferplus_path}")
            sess = ort.InferenceSession(self.ferplus_path, opts, providers=["CPUExecutionProvider"])
        elif mtype == "vit":
            if not os.path.exists(self.vit_path):
                raise FileNotFoundError(f"ViT model not found at {self.vit_path}")
            sess = ort.InferenceSession(self.vit_path, opts, providers=["CPUExecutionProvider"])
        else:
            raise ValueError(f"Unknown model_type: {mtype}. Choose 'ferplus' or 'vit'.")

        self._sessions[mtype] = sess
        return sess

    def switch_model(self, mtype: str):
        """Switch between 'ferplus' and 'vit'."""
        mtype = mtype.lower()
        if mtype not in ("ferplus", "vit"):
            raise ValueError(f"Invalid model type: {mtype}")
        self._load_session(mtype)
        self.model_type = mtype
        self._prev_probs.clear()

    def predict(
        self,
        face_crop: np.ndarray,
        track_id: int = 0,
        apply_smoothing: bool = True,
    ) -> Optional[EmotionResult]:
        """Predict emotion probabilities and dominant label for a cropped face image (BGR)."""
        if face_crop is None or face_crop.size == 0:
            return None

        h, w = face_crop.shape[:2]
        if h < 10 or w < 10:
            return None

        sess = self._load_session(self.model_type)

        if self.model_type == "ferplus":
            # Grayscale 64x64
            if len(face_crop.shape) == 3:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_crop
            resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
            blob = resized.astype(np.float32).reshape(1, 1, 64, 64)
            input_name = sess.get_inputs()[0].name
            logits = sess.run(None, {input_name: blob})[0][0]
            classes = self.FERPLUS_CLASSES

        else:  # vit
            # RGB 224x224 normalized
            if len(face_crop.shape) == 2:
                rgb = cv2.cvtColor(face_crop, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - [0.5, 0.5, 0.5]) / [0.5, 0.5, 0.5]
            blob = np.transpose(norm, (2, 0, 1)).reshape(1, 3, 224, 224).astype(np.float32)
            input_name = sess.get_inputs()[0].name
            logits = sess.run(None, {input_name: blob})[0][0]
            classes = self.VIT_CLASSES

        # Softmax with numerical stability
        exp_logits = np.exp(logits - np.max(logits))
        raw_probs = exp_logits / np.sum(exp_logits)

        current_probs = {cls_name: float(p) for cls_name, p in zip(classes, raw_probs)}

        # Temporal Exponential Moving Average (EMA) smoothing
        if apply_smoothing and track_id in self._prev_probs:
            prev = self._prev_probs[track_id]
            smoothed_probs = {}
            for cls_name, curr_p in current_probs.items():
                prev_p = prev.get(cls_name, curr_p)
                smoothed_probs[cls_name] = self.ema_alpha * curr_p + (1.0 - self.ema_alpha) * prev_p
            # Re-normalize
            total = sum(smoothed_probs.values()) or 1.0
            probs = {k: v / total for k, v in smoothed_probs.items()}
        else:
            probs = current_probs

        self._prev_probs[track_id] = probs

        # Find dominant emotion
        top_label = max(probs, key=probs.get)
        confidence = probs[top_label]
        emoji = EMOJI_MAP.get(top_label, "🙂")
        color = EMOTION_COLORS.get(top_label, (255, 255, 255))

        return EmotionResult(
            label=top_label,
            confidence=confidence,
            emoji=emoji,
            probabilities=probs,
            color_bgr=color,
        )

    def reset_tracking(self, track_id: Optional[int] = None):
        """Reset temporal smoothing history."""
        if track_id is None:
            self._prev_probs.clear()
        elif track_id in self._prev_probs:
            del self._prev_probs[track_id]
