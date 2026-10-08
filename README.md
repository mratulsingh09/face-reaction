# 👁️ Real-Time Facial Expression Recognition using Computer Vision & AI

A high-performance, real-time facial expression and emotion recognition system powered by modern Deep Learning and Computer Vision.

The system features dual AI model architectures: an ultra-fast **FERPlus CNN** for high-framerate real-time video processing (35–45+ FPS on CPU) and a high-precision **Vision Transformer (ViT)** for deep facial emotion analysis. Face detection is driven by OpenCV's state-of-the-art **YuNet DNN** detector with landmark extraction.

---

## 🌟 Key Highlights

- **⚡ Dual AI Model Architectures**:
  - **FERPlus CNN (Default)**: 8 emotion classes (*Neutral, Happiness, Surprise, Sadness, Anger, Disgust, Fear, Contempt*). Ultra-low latency (~25ms CPU inference).
  - **Vision Transformer (ViT)**: 7 emotion classes (*Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise*). High-precision attention-based classification.
- **🎯 Robust Deep Learning Face Detection**:
  - Powered by OpenCV **YuNet DNN** (`yunet.onnx`), delivering high detection recall across diverse lighting, orientations, and partial occlusions with 5 facial landmarks (eyes, nose, mouth corners).
- **👥 Multi-Face Tracking & Identity Continuity**:
  - Centroid and IoU-based tracking with persistent face IDs (`#1`, `#2`, etc.) across frames.
- **🌊 Temporal Exponential Moving Average (EMA) Smoothing**:
  - Eliminates flickering predictions between consecutive frames for stable emotion recognition.
- **💻 Dual Interface Options**:
  - **Interactive Web Dashboard**: Modern dark-themed dashboard with live webcam processing, dynamic emoji reactions, spectrum bars, and real-time Chart.js emotion timeline.
  - **Native OpenCV Desktop HUD**: Lightweight desktop window with cyberpunk corner brackets, landmark overlays, telemetry status bar, and in-frame probability spectrum.
- **📸 Media Batch Processing**:
  - CLI tool to analyze recorded video files (`.mp4`, `.avi`, `.mov`) or photo collections with annotated outputs and detailed JSON emotion logs.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    A["Camera / Video Feed"] --> B["OpenCV Frame Capture"]
    B --> C["YuNet DNN Face Detector"]
    C --> D["Multi-Face Centroid Tracker"]
    D --> E["Face Alignment & ROI Extraction"]
    E --> F{"Active Emotion Model"}
    F -->|Real-Time Mode| G["FERPlus CNN (64x64 Grayscale)"]
    F -->|Precision Mode| H["Vision Transformer ViT (224x224 RGB)"]
    G --> I["Softmax & EMA Temporal Smoothing"]
    H --> I
    I --> J["Visualization & HUD Overlay Engine"]
    J --> K1["Native Desktop Window (OpenCV)"]
    J --> K2["Web Dashboard (FastAPI + HTML5/JS)"]
    J --> K3["Export Snapshots & JSON Telemetry"]
```

---

## 📁 Project Structure

```text
d:\FACE REACTION\
├── engine\
│   ├── __init__.py           # Engine exports
│   ├── detector.py           # YuNet DNN face detection & landmarks
│   ├── classifier.py         # FERPlus CNN & ViT classifiers with EMA smoothing
│   ├── tracker.py            # Centroid & IoU multi-face tracker
│   └── visualizer.py         # Bounding boxes, telemetry bar, & HUD probability spectrum
├── models\
│   ├── yunet.onnx            # OpenCV YuNet Face Detector
│   ├── emotion-ferplus-8.onnx# Microsoft FERPlus 8-class CNN model
│   └── vit-face-expression.onnx # ViT 7-class Vision Transformer model
├── static\
│   ├── index.html            # Web dashboard HTML5 interface
│   ├── style.css             # Glassmorphism dark cyberpunk UI
│   └── app.js                # Frontend streaming, Chart.js timeline, controls
├── snapshots\                # Directory for captured snapshots & metadata
├── app.py                    # FastAPI web server and browser webcam API
├── main_webcam.py            # Native OpenCV desktop webcam application
├── process_media.py          # Batch processing CLI for images and video files
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation

Ensure you have Python 3.10+ installed:

```powershell
pip install -r requirements.txt
```

*(All required ONNX models are already downloaded and stored locally in the `models/` directory).*

---

### 2. Launch the Web Dashboard (Recommended)

Start the local web application:

```powershell
python app.py
```

Then open your browser at:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

**Web Dashboard Features:**
- **Browser Camera Mode**: Runs your browser webcam directly with zero driver configuration.
- **Server Stream Mode**: Streams the host machine's hardware camera.
- **Live Emotion Reaction**: Big animated emoji reflecting your real-time emotion.
- **Live Spectrum Bars**: Real-time confidence bars for every emotion.
- **Emotion Dynamics Chart**: Rolling timeline graph showing how your mood shifts over time.
- **Dynamic Controls**: Switch models on-the-fly, tune smoothing factor, and adjust face threshold.
- **Snapshots**: Capture photos with full emotion telemetry metadata.

---

### 3. Launch Native OpenCV Desktop App

To run the standalone native OpenCV window:

```powershell
python main_webcam.py
```

#### Keyboard Shortcuts:
| Key | Action |
|:---:|:---|
| **`M`** | Toggle Model (`FERPlus CNN` ↔ `ViT Transformer`) |
| **`L`** | Toggle Facial Landmarks on/off |
| **`H`** | Toggle Emotion Spectrum side HUD panel |
| **`S`** | Save snapshot & JSON metadata to `snapshots/` |
| **`Q` / `ESC`** | Quit application and print session summary |

#### Custom Options:
```powershell
# Run with high-accuracy ViT model
python main_webcam.py --model vit

# Use higher resolution (720p)
python main_webcam.py --width 1280 --height 720

# Adjust temporal smoothing sensitivity (0.1 to 1.0)
python main_webcam.py --smoothing 0.8
```

---

### 4. Process Images or Recorded Videos

Analyze recorded videos or photo files from the command line:

```powershell
# Analyze a single photo
python process_media.py --input photo.jpg --export-json results.json

# Process a recorded video and export annotated video
python process_media.py --input interview.mp4 --output interview_annotated.mp4 --export-json video_stats.json
```

---

## 📊 Emotion Classes

| Emotion | FERPlus (8 classes) | ViT (7 classes) | Emoji | Theme Color |
|---|:---:|:---:|:---:|:---:|
| **Happiness** | ✅ | ✅ | 😄 | Emerald Green |
| **Neutral** | ✅ | ✅ | 😐 | Cool Gray |
| **Surprise** | ✅ | ✅ | 😲 | Bright Amber |
| **Sadness** | ✅ | ✅ | 😢 | Sky Blue |
| **Anger** | ✅ | ✅ | 😡 | Rose Red |
| **Disgust** | ✅ | ✅ | 🤢 | Forest Green |
| **Fear** | ✅ | ✅ | 😨 | Electric Purple |
| **Contempt** | ✅ | ❌ | 😏 | Khaki Sand |

---

## ⚡ Performance Benchmark (CPU)

- **YuNet Face Detection**: ~3–6 ms / frame
- **FERPlus CNN Inference**: ~20–26 ms / face (yielding **35–45+ FPS** total)
- **Vision Transformer Inference**: ~250–280 ms / face
