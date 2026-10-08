// Real-Time Facial Expression Recognition Frontend Script

let isCameraRunning = false;
let currentMode = "client"; // "client" or "server"
let videoStream = null;
let animationFrameId = null;
let isProcessing = false;
let isStartingCamera = false;
let apiBaseUrl = window.location.origin;

function getApiOrigins() {
    const origins = [apiBaseUrl];
    if (window.location.hostname === "localhost" ||
        window.location.hostname === "127.0.0.1") {
        origins.push("http://127.0.0.1:8000", "http://localhost:8000");
    }
    return [...new Set(origins)];
}

async function fetchApi(path, options) {
    let lastError;

    for (const origin of getApiOrigins()) {
        try {
            const response = await fetch(`${origin}${path}`, options);
            if (response.status === 404 || response.status === 405) {
                lastError = new Error(`API at ${origin} returned ${response.status}`);
                continue;
            }

            apiBaseUrl = origin;
            return response;
        } catch (error) {
            lastError = error;
        }
    }

    throw new Error(
        `Cannot reach the face-detection API. Start it with "python app.py" and open http://127.0.0.1:8000. ${lastError ? lastError.message : ""}`
    );
}

// DOM Elements
const videoEl = document.getElementById("clientVideo");
const canvasEl = document.getElementById("clientCanvas");
const serverStreamEl = document.getElementById("serverStream");
const ctx = canvasEl.getContext("2d");

const cameraPrompt = document.getElementById("cameraPrompt");
const cameraPromptMessage = document.getElementById("cameraPromptMessage");
const videoStatus = document.getElementById("videoStatus");
const btnStartCam = document.getElementById("btnStartCam");
const btnToggleCam = document.getElementById("btnToggleCam");
const btnCapture = document.getElementById("btnCapture");
const btnModeClient = document.getElementById("btnModeClient");
const btnModeServer = document.getElementById("btnModeServer");

const teleFps = document.getElementById("teleFps");
const teleLat = document.getElementById("teleLat");
const teleFaces = document.getElementById("teleFaces");

const domEmoji = document.getElementById("domEmoji");
const domLabel = document.getElementById("domLabel");
const domConfBar = document.getElementById("domConfBar");
const domConfText = document.getElementById("domConfText");

const spectrumBarsContainer = document.getElementById("spectrumBars");
const selectModel = document.getElementById("selectModel");
const rangeSmoothing = document.getElementById("rangeSmoothing");
const valSmoothing = document.getElementById("valSmoothing");
const rangeThresh = document.getElementById("rangeThresh");
const valThresh = document.getElementById("valThresh");
const chkLandmarks = document.getElementById("chkLandmarks");
const chkHud = document.getElementById("chkHud");
const badgeModel = document.getElementById("badgeModel");

const snapshotsStrip = document.getElementById("snapshotsStrip");
const snapCount = document.getElementById("snapCount");

// Color mapping for spectrum bars
const EMOTION_HEX = {
    "Neutral": "#94a3b8",
    "Happiness": "#10b981",
    "Happy": "#10b981",
    "Surprise": "#facc15",
    "Sadness": "#38bdf8",
    "Sad": "#38bdf8",
    "Anger": "#f43f5e",
    "Angry": "#f43f5e",
    "Disgust": "#22c55e",
    "Fear": "#a855f7",
    "Contempt": "#f97316"
};

// Initialize Chart.js
const chartCanvas = document.getElementById("timelineChart").getContext("2d");
const maxDataPoints = 25;
const timelineChart = new Chart(chartCanvas, {
    type: "line",
    data: {
        labels: Array(maxDataPoints).fill(""),
        datasets: [
            {
                label: "Happiness",
                borderColor: "#10b981",
                backgroundColor: "rgba(16, 185, 129, 0.1)",
                data: Array(maxDataPoints).fill(0),
                tension: 0.35,
                borderWidth: 2,
                pointRadius: 0
            },
            {
                label: "Surprise",
                borderColor: "#facc15",
                backgroundColor: "transparent",
                data: Array(maxDataPoints).fill(0),
                tension: 0.35,
                borderWidth: 1.5,
                pointRadius: 0
            },
            {
                label: "Sadness",
                borderColor: "#38bdf8",
                backgroundColor: "transparent",
                data: Array(maxDataPoints).fill(0),
                tension: 0.35,
                borderWidth: 1.5,
                pointRadius: 0
            },
            {
                label: "Anger",
                borderColor: "#f43f5e",
                backgroundColor: "transparent",
                data: Array(maxDataPoints).fill(0),
                tension: 0.35,
                borderWidth: 1.5,
                pointRadius: 0
            },
            {
                label: "Neutral",
                borderColor: "#94a3b8",
                backgroundColor: "transparent",
                data: Array(maxDataPoints).fill(0),
                tension: 0.35,
                borderWidth: 1.5,
                pointRadius: 0
            }
        ]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 120 },
        scales: {
            x: { display: false },
            y: {
                min: 0,
                max: 100,
                ticks: {
                    color: "#64748b",
                    font: { size: 10, family: "JetBrains Mono" },
                    stepSize: 50
                },
                grid: { color: "rgba(255, 255, 255, 0.05)" }
            }
        },
        plugins: {
            legend: {
                display: true,
                position: "top",
                labels: {
                    boxWidth: 8,
                    boxHeight: 8,
                    color: "#94a3b8",
                    font: { size: 10, family: "Plus Jakarta Sans" }
                }
            }
        }
    }
});

// FPS calculation
let lastFrameTime = performance.now();
let frameCounter = 0;
let displayedFps = 0;

async function startCamera() {
    if (isCameraRunning || isStartingCamera || currentMode !== "client") return;

    isStartingCamera = true;
    cameraPromptMessage.textContent = "Connecting to camera...";
    btnStartCam.disabled = true;
    videoStatus.style.display = "none";

    try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error("Camera access requires a secure page. Open this app at http://localhost:8000 or use HTTPS.");
        }

        videoStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        });
        videoEl.srcObject = videoStream;
        await videoEl.play();

        isCameraRunning = true;
        cameraPrompt.style.display = "none";
        videoStatus.textContent = "";
        btnToggleCam.innerHTML = "⏹️ Stop Camera";

        // Setup canvas size
        canvasEl.width = videoEl.videoWidth || 640;
        canvasEl.height = videoEl.videoHeight || 480;

        processLoop();
    } catch (err) {
        console.error("Camera access error:", err);
        if (videoStream) {
            videoStream.getTracks().forEach(track => track.stop());
            videoStream = null;
        }

        const messages = {
            NotAllowedError: "Camera permission was blocked. Allow camera access for this site, then try again.",
            NotFoundError: "No camera was found. Connect a camera or try Server Stream mode.",
            NotReadableError: "The camera is busy in another app. Close other camera apps and try again.",
            SecurityError: "Camera access is blocked. Open this app on localhost or use HTTPS."
        };
        cameraPromptMessage.textContent = messages[err.name] || `Could not start camera: ${err.message}`;
        cameraPrompt.style.display = "flex";
    } finally {
        isStartingCamera = false;
        btnStartCam.disabled = false;
    }
}

function stopCamera() {
    isCameraRunning = false;
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
        videoStream = null;
    }
    videoEl.srcObject = null;
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    videoStatus.style.display = "none";
    cameraPromptMessage.textContent = "Camera is currently off";
    cameraPrompt.style.display = "flex";
    btnToggleCam.innerHTML = "▶️ Start Camera";
}

// Client loop: grab frame, send to backend, draw result
async function processLoop() {
    if (!isCameraRunning || currentMode !== "client") return;

    if (!isProcessing && videoEl.readyState === videoEl.HAVE_ENOUGH_DATA) {
        isProcessing = true;
        const tempCanvas = document.createElement("canvas");
        tempCanvas.width = 640;
        tempCanvas.height = 480;
        const tempCtx = tempCanvas.getContext("2d");
        
        // Mirror horizontally
        tempCtx.translate(640, 0);
        tempCtx.scale(-1, 1);
        tempCtx.drawImage(videoEl, 0, 0, 640, 480);

        const base64Data = tempCanvas.toDataURL("image/jpeg", 0.75);

        try {
            const resp = await fetchApi("/api/process_frame", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image_base64: base64Data,
                    model: selectModel.value,
                    score_threshold: parseFloat(rangeThresh.value),
                    smoothing: parseFloat(rangeSmoothing.value),
                    show_landmarks: chkLandmarks.checked,
                    show_hud: chkHud.checked
                })
            });

            if (!resp.ok) {
                throw new Error(
                    `Frame processing failed (${resp.status}). Start the backend with "python app.py" and open http://127.0.0.1:8000.`
                );
            }
            const data = await resp.json();
            handleProcessResult(data);
            videoStatus.style.display = "none";
        } catch (e) {
            console.error("Error processing frame:", e);
            videoStatus.textContent = `Face detection is unavailable: ${e.message}`;
            videoStatus.style.display = "block";
        } finally {
            isProcessing = false;
        }
    }

    // Compute FPS
    frameCounter++;
    const now = performance.now();
    if (now - lastFrameTime >= 1000) {
        displayedFps = frameCounter;
        frameCounter = 0;
        lastFrameTime = now;
        teleFps.textContent = `${displayedFps} FPS`;
    }

    animationFrameId = requestAnimationFrame(processLoop);
}

function handleProcessResult(data) {
    if (!data) return;

    // 1. Draw annotated image onto display canvas
    if (data.annotated_image) {
        const img = new Image();
        img.onload = () => {
            canvasEl.width = img.width;
            canvasEl.height = img.height;
            ctx.drawImage(img, 0, 0);
        };
        img.src = data.annotated_image;
    }

    // 2. Telemetry
    teleLat.textContent = `${data.latency_ms || 0} ms`;
    teleFaces.textContent = `${data.faces ? data.faces.length : 0} Faces`;

    // 3. Dominant Emotion Widget
    if (data.primary) {
        const p = data.primary;
        domEmoji.textContent = p.emoji || "🙂";
        domEmoji.style.transform = "scale(1.15)";
        setTimeout(() => domEmoji.style.transform = "scale(1.0)", 150);

        domLabel.textContent = p.emotion;
        const pct = Math.round(p.confidence * 100);
        domConfBar.style.width = `${pct}%`;
        domConfText.textContent = `Confidence: ${pct}% (Person #${p.track_id})`;

        // Update Spectrum Bars
        updateSpectrum(p.probabilities, p.emotion);

        // Update Timeline Chart
        updateChart(p.probabilities);
    } else {
        domLabel.textContent = "No Face Detected";
        domEmoji.textContent = "👤";
        domConfBar.style.width = "0%";
        domConfText.textContent = "Stand in front of camera";
    }
}

function updateSpectrum(probs, activeLabel) {
    if (!probs) return;
    spectrumBarsContainer.innerHTML = "";

    const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);

    sorted.forEach(([cls, val]) => {
        const row = document.createElement("div");
        row.className = `spectrum-row ${cls === activeLabel ? "active" : ""}`;

        const pct = Math.round(val * 100);
        const color = EMOTION_HEX[cls] || "#6366f1";

        row.innerHTML = `
            <span class="spectrum-name">${cls}</span>
            <div class="spectrum-track">
                <div class="spectrum-fill" style="width: ${pct}%; background: ${color}"></div>
            </div>
            <span class="spectrum-val">${pct}%</span>
        `;
        spectrumBarsContainer.appendChild(row);
    });
}

function updateChart(probs) {
    if (!probs) return;

    const datasetMap = {
        "Happiness": probs["Happiness"] || probs["Happy"] || 0,
        "Surprise": probs["Surprise"] || 0,
        "Sadness": probs["Sadness"] || probs["Sad"] || 0,
        "Anger": probs["Anger"] || probs["Angry"] || 0,
        "Neutral": probs["Neutral"] || 0
    };

    timelineChart.data.datasets.forEach(ds => {
        const val = (datasetMap[ds.label] || 0) * 100;
        ds.data.shift();
        ds.data.push(Math.round(val));
    });

    timelineChart.update("none");
}

// Mode Switching
btnModeClient.addEventListener("click", () => {
    if (currentMode === "client") return;
    currentMode = "client";
    btnModeClient.classList.add("active");
    btnModeServer.classList.remove("active");

    serverStreamEl.style.display = "none";
    canvasEl.style.display = "block";
    serverStreamEl.src = "";
    cameraPromptMessage.textContent = "Camera is currently off";

    startCamera();
});

btnModeServer.addEventListener("click", () => {
    if (currentMode === "server") return;
    currentMode = "server";
    btnModeServer.classList.add("active");
    btnModeClient.classList.remove("active");

    stopCamera();
    cameraPrompt.style.display = "none";
    videoStatus.style.display = "none";
    canvasEl.style.display = "none";
    serverStreamEl.style.display = "block";
    serverStreamEl.src = `${apiBaseUrl}/video_feed`;
});

// UI Event Listeners
btnStartCam.addEventListener("click", startCamera);
btnToggleCam.addEventListener("click", () => {
    if (isCameraRunning) {
        stopCamera();
    } else {
        startCamera();
    }
});

selectModel.addEventListener("change", async (e) => {
    const val = e.target.value;
    badgeModel.textContent = val === "ferplus" ? "FERPlus CNN" : "ViT Transformer";
    await fetchApi("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: val })
    });
});

rangeSmoothing.addEventListener("input", (e) => {
    valSmoothing.textContent = parseFloat(e.target.value).toFixed(2);
});

rangeThresh.addEventListener("input", (e) => {
    valThresh.textContent = parseFloat(e.target.value).toFixed(2);
});

// Snapshot capture
btnCapture.addEventListener("click", async () => {
    if (!canvasEl) return;
    const base64Data = canvasEl.toDataURL("image/jpeg", 0.9);

    try {
        const resp = await fetchApi("/api/snapshot", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: base64Data })
        });
        const data = await resp.json();
        if (data.status === "success") {
            loadSnapshots();
        }
    } catch (e) {
        console.error("Snapshot error:", e);
    }
});

async function loadSnapshots() {
    try {
        const resp = await fetchApi("/api/snapshots");
        const data = await resp.json();
        if (data.snapshots && data.snapshots.length > 0) {
            snapshotsStrip.innerHTML = "";
            snapCount.textContent = data.snapshots.length;
            data.snapshots.slice(0, 10).forEach(s => {
                const img = document.createElement("img");
                img.src = s.url;
                img.className = "snapshot-thumb";
                img.title = s.filename;
                img.onclick = () => window.open(s.url, "_blank");
                snapshotsStrip.appendChild(img);
            });
        }
    } catch (e) {
        console.error("Error loading snapshots:", e);
    }
}

// Auto load snapshots on startup
loadSnapshots();

// Automatically start camera on load if on client mode
window.addEventListener("DOMContentLoaded", () => {
    startCamera();
});
