# Autonomous Traffic Monitoring Agent

Real-time traffic monitoring from video using YOLOv8 + ByteTrack and an agentic Perceive-Reason-Act loop. It detects and tracks vehicles, counts flow across a virtual line, triggers alerts for congestion and sudden stops, and streams live insights to a FastAPI dashboard.

## Highlights

- Real-time vehicle detection and tracking (YOLOv8 + ByteTrack)
- Agentic reasoning for congestion and stop alerts
- Live dashboard with MJPEG stream, rolling chart, alerts, heatmap, and source switcher
- Offline batch mode for annotated videos and reports
- CPU-friendly defaults, with optional GPU usage

## Architecture

```mermaid
flowchart LR
   V[Video Source] --> D[YOLOv8 Detector]
   D --> T[ByteTrack Tracker]
   T --> A[Agent: Perceive-Reason-Act]
   A --> M[Metrics + Alerts]
   M --> L[Logs / Reports]
   M --> S[FastAPI Live Dashboard]
```

## Quickstart (Windows)

Use Python 3.11 for best compatibility with numpy and scipy.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Live Dashboard (MP4, webcam, RTSP)

Run the live dashboard with FastAPI + MJPEG streaming and open http://localhost:8000.

```powershell
$env:VIDEO_SOURCE="data\sample1.mp4"
$env:LOOP_VIDEO="1"
$env:MODEL_PATH="yolov8n.pt"
python -m uvicorn src.realtime_server:app --host 0.0.0.0 --port 8000
```

You can switch sources from the UI input field or by POSTing to `/config/source`.

## Offline Batch Run

```python
from src.detector import TrafficDetector
from src.tracker import TrafficTracker
from src.agent import TrafficAgent

video_path = "data/sample1.mp4"

detector = TrafficDetector(model_path="yolov8n.pt", device="cpu")
tracker = TrafficTracker(class_name_lookup=detector.class_names)
agent = TrafficAgent(detector=detector, tracker=tracker)

agent.run(video_path=video_path, output_video_path="outputs/annotated_video.mp4")
```

## Data

- Place MP4 files under `data/`, for example `data/sample1.mp4`.
- Optional helper for YouTube downloads:
   - `yt-dlp -f mp4 -o data/sample.mp4 "<video_url>"`
- UA-DETRAC is optional. If used, place it under `data/UA-DETRAC/`.

## Configuration

Environment variables:

- VIDEO_SOURCE: 0 (webcam), rtsp://..., or a local MP4 path
- MODEL_PATH: YOLO model file (default: yolov8n.pt)
- DEVICE: cpu or cuda
- DETECT_CONF: detection confidence (default: 0.25)
- FRAME_STRIDE: process every Nth frame (default: 1)
- MAX_WIDTH: resize frames to this width (default: 960)
- LOG_EVENTS: 1 to write logs, 0 to disable (default: 1)
- LOOP_VIDEO: 1 to loop video files, 0 otherwise (default: 0)

## Outputs

- `outputs/annotated_video.mp4`: annotated result video
- `outputs/logs/events.csv`: alert and count events
- `outputs/reports/`: plots and report artifacts
- `outputs/annotated_frames/`: per-frame image exports (optional)
