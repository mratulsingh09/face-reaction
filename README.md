# Face Reaction â€” Real-Time Facial Emotion Detection

**Face Reaction** is a real-time facial expression recognition application powered by **FastAPI**, **OpenCV**, and **ONNX Runtime**. It detects faces with **YuNet** (`models/yunet.onnx`), classifies emotions with **FER+** (`models/emotion-ferplus-8.onnx`), smooths predictions across frames, and serves a live web dashboard alongside CLI webcam/media processing scripts.

---

## Key Features

- **ONNX Inference Pipeline (`engine/`)**: Fast CPU/GPU inference using `yunet.onnx` for face detection and `emotion-ferplus-8.onnx` for 8-class emotion classification.
- **Temporal Tracking & Visualization**: Smooths bounding boxes and emotion labels across frames (`tracker.py`, `visualizer.py`).
- **FastAPI Web Dashboard (`app.py` + `static/`)**: Supports live webcam feed (`/video_feed`), frame processing (`POST /api/process_frame`), runtime settings (`GET/POST /api/settings`), and snapshot capture/listing (`GET/POST /api/snapshot(s)`).
- **Standalone CLI Tools**: Run directly from the terminal on a webcam (`main_webcam.py`) or saved image/video files (`process_media.py`).

---

## System Architecture

```mermaid
flowchart LR
    CAM["Webcam / Image / Video<br/>(Browser or CLI)"] --> API["FastAPI Server<br/>(app.py)"]
    CLI["CLI Scripts<br/>(main_webcam.py / process_media.py)"] --> DET
    API --> DET["Face Detector<br/>(engine/detector.py Â· yunet.onnx)"]
    DET --> CLS["Emotion Classifier<br/>(engine/classifier.py Â· emotion-ferplus-8.onnx)"]
    CLS --> TRK["Temporal Tracker<br/>(engine/tracker.py)"]
    TRK --> VIS["Overlay Visualizer<br/>(engine/visualizer.py)"]
    VIS -->|MJPEG / JSON| UI["Web UI<br/>(static/index.html, app.js, style.css)"]
```

---

## Project Structure

```text
face-reaction/
â”œâ”€â”€ app.py                     # FastAPI server, MJPEG /video_feed, and REST API endpoints
â”œâ”€â”€ main_webcam.py             # Standalone OpenCV webcam emotion detection script
â”œâ”€â”€ process_media.py           # Batch/CLI image and video emotion processor
â”œâ”€â”€ requirements.txt           # OpenCV, ONNX Runtime, NumPy, FastAPI, Uvicorn, Pillow, Pydantic
â”œâ”€â”€ README.md                  # Project documentation
â”œâ”€â”€ engine/
â”‚   â”œâ”€â”€ __init__.py            # Package exports
â”‚   â”œâ”€â”€ detector.py            # YuNet ONNX face detector
â”‚   â”œâ”€â”€ classifier.py          # FER+ ONNX emotion classifier
â”‚   â”œâ”€â”€ tracker.py             # Multi-frame face & emotion smoothing
â”‚   â””â”€â”€ visualizer.py          # Bounding box, label, and HUD overlay renderer
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ yunet.onnx             # YuNet face detection model
â”‚   â””â”€â”€ emotion-ferplus-8.onnx # FER+ 8-class facial expression model
â””â”€â”€ static/
    â”œâ”€â”€ index.html             # Web dashboard UI
    â”œâ”€â”€ app.js                 # Frontend camera/frame streaming & snapshot controls
    â””â”€â”€ style.css              # Dashboard styling
```

---

## Run on Your Laptop (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start the FastAPI web dashboard
uvicorn app:app --reload --port 8000
```

Or run the standalone scripts:

```powershell
python main_webcam.py
python process_media.py
```

---

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the web dashboard (`static/index.html`) |
| `GET` | `/video_feed` | Live annotated MJPEG webcam stream |
| `POST` | `/api/process_frame` | Runs detection + emotion classification on an uploaded frame |
| `GET` / `POST` | `/api/settings` | Read or update detection/overlay settings |
| `POST` / `GET` | `/api/snapshot` / `/api/snapshots` | Save or list captured emotion snapshots |
