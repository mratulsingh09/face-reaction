"""Face detection module using OpenCV YuNet DNN."""

import os
from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np


@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    landmarks: List[Tuple[int, int]]  # 5 facial landmarks: right eye, left eye, nose, right mouth, left mouth
    score: float


class FaceDetector:
    def __init__(
        self,
        model_path: str = "models/yunet.onnx",
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YuNet model not found at: {model_path}")

        self.model_path = model_path
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._input_size = (320, 320)

        # Initialize detector
        self.detector = cv2.FaceDetectorYN_create(
            self.model_path,
            "",
            self._input_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """Detect faces in a BGR frame."""
        h, w = frame.shape[:2]
        if (w, h) != self._input_size:
            self._input_size = (w, h)
            self.detector.setInputSize((w, h))

        _, faces = self.detector.detect(frame)
        results: List[FaceDetection] = []

        if faces is None:
            return results

        for face in faces:
            score = float(face[14])
            if score < self.score_threshold:
                continue

            x = max(0, int(face[0]))
            y = max(0, int(face[1]))
            bw = int(face[2])
            bh = int(face[3])

            # Clip bounding box within frame dimensions
            bw = min(bw, w - x)
            bh = min(bh, h - y)

            if bw <= 10 or bh <= 10:
                continue

            # 5 landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner
            landmarks = [
                (int(face[4]), int(face[5])),
                (int(face[6]), int(face[7])),
                (int(face[8]), int(face[9])),
                (int(face[10]), int(face[11])),
                (int(face[12]), int(face[13])),
            ]

            results.append(
                FaceDetection(
                    bbox=(x, y, bw, bh),
                    landmarks=landmarks,
                    score=score,
                )
            )

        return results
