"""Batch processing CLI for static images and video files with facial expression recognition."""

import argparse
import json
import os
import sys
import time
from typing import Dict, List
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
    parser = argparse.ArgumentParser(description="Process Images or Video Files for Facial Expression Recognition")
    parser.add_argument("--input", "-i", required=True, help="Path to input image or video file")
    parser.add_argument("--output", "-o", default=None, help="Path to output annotated file (optional)")
    parser.add_argument(
        "--model",
        default="ferplus",
        choices=["ferplus", "vit"],
        help="Emotion model: 'ferplus' (fast CNN) or 'vit' (high-accuracy ViT)",
    )
    parser.add_argument("--score-thresh", type=float, default=0.6, help="Face detection threshold (default: 0.6)")
    parser.add_argument("--smoothing", type=float, default=0.65, help="EMA smoothing factor (default: 0.65)")
    parser.add_argument("--no-hud", action="store_true", help="Disable HUD side panel in output")
    parser.add_argument("--export-json", default=None, help="Path to export JSON detection metadata")
    return parser.parse_args()


def process_image(args, detector: FaceDetector, classifier: EmotionClassifier):
    img = cv2.imread(args.input)
    if img is None:
        print(f"[ERROR] Could not read image file: {args.input}")
        sys.exit(1)

    print(f"[INFO] Processing image: {args.input} ({img.shape[1]}x{img.shape[0]})")
    t0 = time.time()

    detections = detector.detect(img)
    print(f"[INFO] Detected {len(detections)} face(s).")

    annotated = img.copy()
    tracker = FaceTracker()
    tracked = tracker.update(detections)

    results_data = []
    face_emotions = []

    for trk in tracked:
        x, y, w, h = trk.detection.bbox
        margin = int(min(w, h) * 0.08)
        cx1 = max(0, x - margin)
        cy1 = max(0, y - margin)
        cx2 = min(img.shape[1], x + w + margin)
        cy2 = min(img.shape[0], y + h + margin)

        crop = img[cy1:cy2, cx1:cx2]
        emotion = classifier.predict(crop, track_id=trk.track_id, apply_smoothing=False)

        if emotion:
            face_emotions.append((trk, emotion))
            results_data.append({
                "face_id": trk.track_id,
                "bbox": [x, y, w, h],
                "score": trk.detection.score,
                "emotion": emotion.label,
                "confidence": emotion.confidence,
                "probabilities": emotion.probabilities,
            })
            print(f" -> Face #{trk.track_id}: {emotion.label} ({emotion.confidence*100:.1f}%) {emotion.emoji}")

    lat_ms = (time.time() - t0) * 1000.0

    # Draw annotations
    for trk, emo in face_emotions:
        draw_face_annotations(annotated, trk, emo, show_landmarks=True)

    draw_telemetry_bar(annotated, 0.0, len(tracked), classifier.model_type.upper(), lat_ms)

    if not args.no_hud and face_emotions:
        draw_hud_panel(annotated, face_emotions[0][1])

    # Save output
    out_path = args.output
    if not out_path:
        base, ext = os.path.splitext(args.input)
        out_path = f"{base}_annotated{ext}"

    cv2.imwrite(out_path, annotated)
    print(f"[SUCCESS] Saved annotated image to: {out_path}")

    if args.export_json:
        with open(args.export_json, "w") as f:
            json.dump({"input": args.input, "faces": results_data}, f, indent=2)
        print(f"[SUCCESS] Saved JSON analysis to: {args.export_json}")


def process_video(args, detector: FaceDetector, classifier: EmotionClassifier):
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video file: {args.input}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[INFO] Processing video: {args.input} ({width}x{height}, {fps:.1f} FPS, {total_frames} frames)")

    out_path = args.output
    if not out_path:
        base, ext = os.path.splitext(args.input)
        out_path = f"{base}_annotated.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    tracker = FaceTracker(max_disappeared=20)
    frame_idx = 0
    t_start = time.time()
    emotion_summary: Dict[str, int] = {}
    video_log = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            t0 = time.time()
            detections = detector.detect(frame)
            tracked = tracker.update(detections)

            face_emotions = []
            frame_records = []

            for trk in tracked:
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
                    emotion_summary[emotion.label] = emotion_summary.get(emotion.label, 0) + 1
                    frame_records.append({
                        "face_id": trk.track_id,
                        "emotion": emotion.label,
                        "confidence": emotion.confidence,
                    })

            lat_ms = (time.time() - t0) * 1000.0

            for trk, emo in face_emotions:
                draw_face_annotations(frame, trk, emo, show_landmarks=True)

            draw_telemetry_bar(frame, fps, len(tracked), classifier.model_type.upper(), lat_ms)

            if not args.no_hud and face_emotions:
                draw_hud_panel(frame, face_emotions[0][1])

            out.write(frame)

            video_log.append({
                "frame": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 2),
                "faces": frame_records,
            })

            frame_idx += 1
            if frame_idx % 30 == 0:
                elapsed = time.time() - t_start
                curr_fps = frame_idx / elapsed
                pct = (frame_idx / max(1, total_frames)) * 100.0
                print(f" -> Processed {frame_idx}/{total_frames} frames ({pct:.1f}%) at {curr_fps:.1f} FPS...")

    finally:
        cap.release()
        out.release()

    total_time = time.time() - t_start
    print(f"\n[SUCCESS] Completed video processing in {total_time:.1f}s. Saved output: {out_path}")

    if emotion_summary:
        print("\nDominant emotions detected:")
        for emo, count in sorted(emotion_summary.items(), key=lambda x: x[1], reverse=True):
            print(f"  {emo:<12}: {count} occurrences")

    if args.export_json:
        with open(args.export_json, "w") as f:
            json.dump({"input": args.input, "summary": emotion_summary, "frames": video_log}, f, indent=2)
        print(f"[SUCCESS] Exported detailed frame log to: {args.export_json}")


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"[ERROR] Input file does not exist: {args.input}")
        sys.exit(1)

    detector = FaceDetector(score_threshold=args.score_thresh)
    classifier = EmotionClassifier(model_type=args.model, ema_alpha=args.smoothing)

    ext = os.path.splitext(args.input)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        process_image(args, detector, classifier)
    elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        process_video(args, detector, classifier)
    else:
        print(f"[ERROR] Unsupported file extension: {ext}")
        sys.exit(1)


if __name__ == "__main__":
    main()
