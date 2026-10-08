"""Real-Time Facial Expression Recognition via Webcam."""

import argparse
import datetime
import json
import os
import sys
import time
from typing import Dict, Optional
import cv2
import numpy as np

# Ensure UTF-8 printing in Windows console
if sys.platform.startswith("win") and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


from engine import (
    FaceDetector,
    EmotionClassifier,
    FaceTracker,
    draw_face_annotations,
    draw_telemetry_bar,
    draw_hud_panel,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Facial Expression Recognition")
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: camera index (e.g. 0) or path to video/image file (default: 0)",
    )
    parser.add_argument(
        "--model",
        default="ferplus",
        choices=["ferplus", "vit"],
        help="Emotion model: 'ferplus' (high-speed CNN, 8 classes) or 'vit' (high-accuracy ViT, 7 classes)",
    )
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.6,
        help="Face detection score threshold (default: 0.6)",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.65,
        help="EMA smoothing alpha for temporal stability (0.0 to 1.0, default: 0.65)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Camera capture width (default: 640)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Camera capture height (default: 480)",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Disable facial landmark points",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable probability distribution side panel",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine input source
    source_val = args.source
    if source_val.isdigit():
        source_val = int(source_val)

    # Ensure snapshots directory exists
    os.makedirs("snapshots", exist_ok=True)

    print("=" * 60)
    print("  Real-Time Facial Expression Recognition (AI & CV)")
    print("=" * 60)
    print(f" Source:            {args.source}")
    print(f" Initial Model:     {args.model.upper()}")
    print(f" Score Threshold:   {args.score_thresh}")
    print(f" EMA Smoothing:     {args.smoothing}")
    print("-" * 60)
    print(" Controls:")
    print("  [M] - Toggle Model (FERPlus CNN <-> ViT Transformer)")
    print("  [L] - Toggle Facial Landmarks")
    print("  [H] - Toggle Probability Spectrum HUD")
    print("  [S] - Save Snapshot to disk")
    print("  [Q] / [ESC] - Quit and export session summary")
    print("=" * 60)

    # Initialize Engine Components
    try:
        detector = FaceDetector(
            model_path="models/yunet.onnx",
            score_threshold=args.score_thresh,
        )
        classifier = EmotionClassifier(
            model_type=args.model,
            ferplus_path="models/emotion-ferplus-8.onnx",
            vit_path="models/vit-face-expression.onnx",
            ema_alpha=args.smoothing,
        )
        tracker = FaceTracker(max_disappeared=15, max_distance=120.0)
    except Exception as e:
        print(f"[ERROR] Failed to initialize AI engine: {e}")
        sys.exit(1)

    # Initialize Video Capture
    cap = cv2.VideoCapture(source_val)
    if isinstance(source_val, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source}")
        print("Tip: If using webcam (0), verify another app is not using your camera.")
        sys.exit(1)

    # UI State flags
    show_landmarks = not args.no_landmarks
    show_hud = not args.no_hud

    # Performance & Statistics Tracking
    fps = 0.0
    frame_count = 0
    start_time = time.time()
    last_fps_time = time.time()
    latency_ms = 0.0

    emotion_counts: Dict[str, int] = {}
    total_detections = 0

    window_name = "Facial Expression Recognition - Real-Time AI"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                # If reading a video file that reached the end, loop or exit
                if not isinstance(source_val, int):
                    print("[INFO] End of video file reached.")
                    break
                print("[WARNING] Empty frame received from camera.")
                time.sleep(0.01)
                continue

            # Mirror webcam horizontally for intuitive preview
            if isinstance(source_val, int):
                frame = cv2.flip(frame, 1)

            t_infer_start = time.time()

            # 1. Face Detection
            detections = detector.detect(frame)

            # 2. Multi-face Tracking
            tracked_faces = tracker.update(detections)

            # 3. Emotion Classification for each tracked face
            face_emotions = []
            for trk in tracked_faces:
                x, y, w, h = trk.detection.bbox
                # Add slight margin to crop
                margin = int(min(w, h) * 0.08)
                crop_x1 = max(0, x - margin)
                crop_y1 = max(0, y - margin)
                crop_x2 = min(frame.shape[1], x + w + margin)
                crop_y2 = min(frame.shape[0], y + h + margin)

                crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                emotion_res = classifier.predict(crop, track_id=trk.track_id)

                if emotion_res:
                    face_emotions.append((trk, emotion_res))
                    emotion_counts[emotion_res.label] = emotion_counts.get(emotion_res.label, 0) + 1
                    total_detections += 1

            t_infer_end = time.time()
            latency_ms = (t_infer_end - t_infer_start) * 1000.0

            # 4. Rendering Visuals
            for trk, emo in face_emotions:
                draw_face_annotations(frame, trk, emo, show_landmarks=show_landmarks)

            # Render Telemetry Top Bar
            model_display = f"{classifier.model_type.upper()} ({'Fast' if classifier.model_type == 'ferplus' else 'Precision'})"
            draw_telemetry_bar(frame, fps, len(tracked_faces), model_display, latency_ms)

            # Render Side HUD for the primary face (if any and enabled)
            if show_hud and face_emotions:
                primary_emotion = face_emotions[0][1]
                draw_hud_panel(frame, primary_emotion)

            # 5. Display Frame
            cv2.imshow(window_name, frame)

            # Frame rate computation
            frame_count += 1
            now = time.time()
            if now - last_fps_time >= 0.5:
                fps = frame_count / (now - last_fps_time)
                frame_count = 0
                last_fps_time = now

            # 6. Key Interactions
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key in (ord("m"), ord("M")):
                # Toggle model
                new_model = "vit" if classifier.model_type == "ferplus" else "ferplus"
                classifier.switch_model(new_model)
                print(f"[INFO] Switched model to: {new_model.upper()}")
            elif key in (ord("l"), ord("L")):
                show_landmarks = not show_landmarks
                print(f"[INFO] Landmarks: {'ON' if show_landmarks else 'OFF'}")
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
                print(f"[INFO] HUD Spectrum: {'ON' if show_hud else 'OFF'}")
            elif key in (ord("s"), ord("S")):
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                save_img_path = f"snapshots/face_{timestamp}.jpg"
                save_meta_path = f"snapshots/face_{timestamp}.json"
                cv2.imwrite(save_img_path, frame)

                meta = {
                    "timestamp": timestamp,
                    "faces_count": len(face_emotions),
                    "model": classifier.model_type,
                    "detections": [
                        {
                            "track_id": trk.track_id,
                            "bbox": list(trk.detection.bbox),
                            "emotion": emo.label,
                            "confidence": emo.confidence,
                            "probabilities": emo.probabilities,
                        }
                        for trk, emo in face_emotions
                    ],
                }
                with open(save_meta_path, "w") as f:
                    json.dump(meta, f, indent=2)

                print(f"[SUCCESS] Saved snapshot to: {save_img_path}")

    except KeyboardInterrupt:
        print("\n[INFO] Session interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

        # Session summary export
        total_time = max(0.1, time.time() - start_time)
        print("\n" + "=" * 60)
        print("           FACIAL EXPRESSION RECOGNITION SUMMARY")
        print("=" * 60)
        print(f" Total Session Duration: {total_time:.1f} seconds")
        print(f" Total Detections:       {total_detections}")
        if emotion_counts:
            dominant = max(emotion_counts, key=emotion_counts.get)
            print(f" Dominant Emotion:       {dominant} ({emotion_counts[dominant]} occurrences)")
            print("-" * 60)
            print(" Emotion Breakdown:")
            for emo, cnt in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
                pct = (cnt / total_detections) * 100.0
                bar = "█" * int(pct / 4)
                print(f"   {emo:<12} {cnt:4d} ({pct:5.1f}%) {bar}")
        print("=" * 60)


if __name__ == "__main__":
    main()
