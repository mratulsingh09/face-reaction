"""FastAPI Web Application & Real-Time Facial Expression Recognition API."""

import base64
import datetime
import io
import json
import os
import time
from typing import Dict, List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, Request, Response, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine import (
    FaceDetector,
    EmotionClassifier,
    FaceTracker,
    draw_face_annotations,
    draw_telemetry_bar,
    draw_hud_panel,
)

app = FastAPI(title="Real-Time Facial Expression Recognition AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure folders exist
os.makedirs("snapshots", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/snapshots", StaticFiles(directory="snapshots"), name="snapshots")

# Global Engine Instances & App State
state = {
    "model_type": "ferplus",
    "score_threshold": 0.6,
    "smoothing": 0.65,
    "show_landmarks": True,
    "show_hud": True,
    "camera_index": 0,
    "cap": None,
    "last_processed_stats": {
        "fps": 0.0,
        "latency_ms": 0.0,
        "faces_count": 0,
        "primary_emotion": "Neutral",
        "primary_emoji": "😐",
        "confidence": 0.0,
    },
    "history": [],
}

detector = FaceDetector(
    model_path="models/yunet.onnx",
    score_threshold=state["score_threshold"],
)

classifier = EmotionClassifier(
    model_type=state["model_type"],
    ferplus_path="models/emotion-ferplus-8.onnx",
    vit_path="models/vit-face-expression.onnx",
    ema_alpha=state["smoothing"],
)

tracker = FaceTracker(max_disappeared=15, max_distance=120.0)


class FrameRequest(BaseModel):
    image_base64: str
    model: Optional[str] = None
    score_threshold: Optional[float] = None
    smoothing: Optional[float] = None
    show_landmarks: Optional[bool] = None
    show_hud: Optional[bool] = None


class SettingsUpdate(BaseModel):
    model: Optional[str] = None
    score_threshold: Optional[float] = None
    smoothing: Optional[float] = None
    show_landmarks: Optional[bool] = None
    show_hud: Optional[bool] = None


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/settings")
async def get_settings():
    return {
        "model": classifier.model_type,
        "score_threshold": detector.score_threshold,
        "smoothing": classifier.ema_alpha,
        "show_landmarks": state["show_landmarks"],
        "show_hud": state["show_hud"],
    }


@app.post("/api/settings")
async def update_settings(settings: SettingsUpdate):
    if settings.model and settings.model != classifier.model_type:
        classifier.switch_model(settings.model)
        state["model_type"] = settings.model

    if settings.score_threshold is not None:
        detector.score_threshold = settings.score_threshold
        state["score_threshold"] = settings.score_threshold

    if settings.smoothing is not None:
        classifier.ema_alpha = settings.smoothing
        state["smoothing"] = settings.smoothing

    if settings.show_landmarks is not None:
        state["show_landmarks"] = settings.show_landmarks

    if settings.show_hud is not None:
        state["show_hud"] = settings.show_hud

    return {"status": "success", "settings": await get_settings()}


@app.post("/api/process_frame")
async def process_frame(req: FrameRequest):
    """Processes a client-side video frame sent from browser camera."""
    t0 = time.time()

    # Update on-the-fly parameters if provided
    if req.model and req.model != classifier.model_type:
        classifier.switch_model(req.model)
    if req.smoothing is not None:
        classifier.ema_alpha = req.smoothing
    if req.score_threshold is not None:
        detector.score_threshold = req.score_threshold

    # Decode base64 frame
    try:
        header, encoded = req.image_base64.split(",", 1) if "," in req.image_base64 else ("", req.image_base64)
        image_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return JSONResponse({"error": "Failed to decode image"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": f"Invalid base64 image: {str(e)}"}, status_code=400)

    # 1. Detection
    detections = detector.detect(frame)

    # 2. Tracking
    tracked_faces = tracker.update(detections)

    # 3. Emotion classification
    faces_data = []
    face_emotions = []

    for trk in tracked_faces:
        x, y, w, h = trk.detection.bbox
        margin = int(min(w, h) * 0.08)
        cx1 = max(0, x - margin)
        cy1 = max(0, y - margin)
        cx2 = min(frame.shape[1], x + w + margin)
        cy2 = min(frame.shape[0], y + h + margin)

        crop = frame[cy1:cy2, cx1:cx2]
        emotion = classifier.predict(crop, track_id=trk.track_id)

        if emotion:
            face_emotions.append((trk, emotion))
            faces_data.append({
                "track_id": trk.track_id,
                "bbox": {"x": x, "y": y, "width": w, "height": h},
                "landmarks": trk.detection.landmarks,
                "score": round(trk.detection.score, 3),
                "emotion": emotion.label,
                "confidence": round(emotion.confidence, 4),
                "emoji": emotion.emoji,
                "probabilities": {k: round(v, 4) for k, v in emotion.probabilities.items()},
            })

    t_infer = time.time()
    latency_ms = (t_infer - t0) * 1000.0

    # 4. Render overlay on frame
    show_lm = req.show_landmarks if req.show_landmarks is not None else state["show_landmarks"]
    show_h = req.show_hud if req.show_hud is not None else state["show_hud"]

    for trk, emo in face_emotions:
        draw_face_annotations(frame, trk, emo, show_landmarks=show_lm)

    model_display = f"{classifier.model_type.upper()}"
    draw_telemetry_bar(frame, 1000.0 / max(1.0, latency_ms), len(tracked_faces), model_display, latency_ms)

    if show_h and face_emotions:
        draw_hud_panel(frame, face_emotions[0][1])

    # Encode back to JPEG
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

    primary = faces_data[0] if faces_data else None

    return {
        "status": "success",
        "faces": faces_data,
        "annotated_image": annotated_b64,
        "latency_ms": round(latency_ms, 1),
        "primary": primary,
    }


@app.post("/api/snapshot")
async def take_snapshot(req: FrameRequest):
    """Saves the current frame and detection metadata to disk."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    filename = f"face_{timestamp}.jpg"
    img_path = os.path.join("snapshots", filename)

    try:
        header, encoded = req.image_base64.split(",", 1) if "," in req.image_base64 else ("", req.image_base64)
        image_bytes = base64.b64decode(encoded)
        with open(img_path, "wb") as f:
            f.write(image_bytes)

        return {"status": "success", "filename": filename, "url": f"/snapshots/{filename}"}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/snapshots")
async def list_snapshots():
    files = []
    if os.path.exists("snapshots"):
        for f in sorted(os.listdir("snapshots"), reverse=True):
            if f.endswith((".jpg", ".png")):
                files.append({
                    "filename": f,
                    "url": f"/snapshots/{f}",
                    "size": os.path.getsize(os.path.join("snapshots", f)),
                })
    return {"snapshots": files}


def generate_mjpeg_stream():
    """Generator for server-side camera MJPEG streaming."""
    cap = cv2.VideoCapture(state["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps = 0.0
    frame_count = 0
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            t0 = time.time()

            detections = detector.detect(frame)
            tracked_faces = tracker.update(detections)

            face_emotions = []
            for trk in tracked_faces:
                x, y, w, h = trk.detection.bbox
                margin = int(min(w, h) * 0.08)
                cx1 = max(0, x - margin)
                cy1 = max(0, y - margin)
                cx2 = min(frame.shape[1], x + w + margin)
                cy2 = min(frame.shape[0], y + h + margin)
                crop = frame[cy1:cy2, cx1:cx2]
                emo = classifier.predict(crop, track_id=trk.track_id)
                if emo:
                    face_emotions.append((trk, emo))

            lat_ms = (time.time() - t0) * 1000.0

            for trk, emo in face_emotions:
                draw_face_annotations(frame, trk, emo, show_landmarks=state["show_landmarks"])

            draw_telemetry_bar(frame, fps, len(tracked_faces), classifier.model_type.upper(), lat_ms)

            if state["show_hud"] and face_emotions:
                draw_hud_panel(frame, face_emotions[0][1])

            # Frame rate
            frame_count += 1
            now = time.time()
            if now - last_time >= 0.5:
                fps = frame_count / (now - last_time)
                frame_count = 0
                last_time = now

            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = jpeg.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
