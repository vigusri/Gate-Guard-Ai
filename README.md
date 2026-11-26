# Gate Guard AI — AI-Powered Access Control & Alerting System

Automated entrance monitoring system for **educational institutes** using real-time face detection and deep-learning face recognition to verify authorized individuals, flag unauthorized personnel, and surface live monitoring alerts.

## Key Capabilities

- **Real-Time Entrance Monitoring**: Captures live webcam video via OpenCV and detects up to `3` faces per frame with **MediaPipe Face Detection**.
- **Deep Learning Face Recognition**: Extracts L2-normalized **ArcFace** embeddings using **InsightFace (`buffalo_l`)** on **ONNX Runtime** and performs cosine-similarity matching against locally enrolled profiles.
- **Instant Unauthorized Flagging & Operator Console**: Highlights authorized entries in green and flags unauthorized personnel in red with bounding-box overlays, live status alerts (`STATUS: UNAUTHORIZED DETECTED`), and similarity scores in a **Tkinter** console.
- **Live Web Monitoring Dashboard**: Embedded HTTP server (`http://127.0.0.1:8088`) streaming the live annotated feed, latest authorized snapshot in 4:3 aspect ratio, metadata (Name, Status, Similarity, Timestamp, Date, Place), and rolling event history.
- **Quality-Checked Enrollment Pipeline**: Interactive capture workflow (`C` to capture, `Q` to quit) enforcing minimum face size, Laplacian blur threshold, and brightness bounds before averaging embeddings into `.npy` files, plus an offline batch embedding builder.
- **Audit Logging & Edge-Ready Baseline**: Logs access attempts with cooldown throttling to `data/logs/access_log.csv` and runs smoothly at `640x480` on Windows desktops and Raspberry Pi devices.

## System Architecture

```mermaid
flowchart LR
    Cam["Webcam Feed (640x480)"] --> Det["MediaPipe Face Detector"]
    Det --> Rec["InsightFace ArcFace Embedder"]
    Rec --> Match["Cosine Similarity Matcher"]
    DB["Local Embeddings (data/faces/*.npy)"] --> Match
    Match -->|"score >= 0.50"| Auth["AUTHORIZED: Green Overlay + Snapshot + CSV Log"]
    Match -->|"score < 0.50"| Unauth["UNAUTHORIZED: Red Overlay + Alert Status + CSV Log"]
    Auth --> Web["Local Web Dashboard (127.0.0.1:8088)"]
    Unauth --> UI["Tkinter Live Console"]
    Auth --> UI
```

## Project Structure

```text
Gate-Guard-Ai/
├── main.py                  # Application entry point (starts web dashboard + Tkinter UI)
├── config.py                # Centralized runtime, threshold, and path configuration
├── download_models.py       # Downloads and configures InsightFace buffalo_l ONNX models
├── build_embeddings.py      # Offline batch builder from data/captures/<person>/*.jpg
├── requirements.txt         # Python dependencies
├── src/
│   ├── face_detector.py     # MediaPipe face detection wrapper
│   ├── face_recognizer.py   # InsightFace ArcFace embedding extraction
│   ├── matcher.py           # Cosine similarity matching and threshold check
│   ├── database.py          # Local .npy face embedding store
│   ├── enroll.py            # Interactive webcam capture with quality filtering
│   ├── event_logger.py      # CSV access event logger
│   └── local_dashboard.py   # Embedded HTTP server & web dashboard UI
├── ui/
│   └── dashboard.py         # Tkinter live monitoring & enrollment interface
├── scripts/
│   ├── setup.ps1 / setup.bat
│   ├── download_models.ps1 / download_models.bat
│   ├── run.ps1 / run.bat
│   └── build_embeddings.ps1 / build_embeddings.bat
├── tests/
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_event_logger.py
│   └── test_matcher.py
└── data/
    ├── faces/               # Enrolled normalized .npy face embeddings (gitignored)
    ├── captures/            # Per-person enrollment face crops (gitignored)
    ├── logs/                # access_log.csv audit trail (gitignored)
    └── dashboard/           # Live frame, snapshots, and events.json (gitignored)
```

## Quick Start (Windows)

### 1. Clone & Set Up Virtual Environment

```powershell
git clone https://github.com/vigusri/Gate-Guard-Ai.git
cd Gate-Guard-Ai
.\scripts\setup.ps1
```

Or with Command Prompt:

```bat
scripts\setup.bat
```

### 2. Download InsightFace Models (One-Time)

```powershell
.\scripts\download_models.ps1
```

Or:

```bat
scripts\download_models.bat
```

This downloads `buffalo_l` into `~/.insightface/models/buffalo_l` and retains `det_10g.onnx` and `w600k_r50.onnx`.

### 3. Run the Application

```powershell
.\scripts\run.ps1
```

Or:

```bat
scripts\run.bat
```

Open the local web monitoring dashboard in your browser:

```text
http://127.0.0.1:8088
```

## Enrollment Workflow

### Interactive GUI Enrollment
1. Launch the application and click **Enroll Person**.
2. Enter the person's name and sample count (default `20`, recommended `15–20`).
3. In the **Enrollment Capture** window:
   - Align the face inside the frame and press `C` to capture each sample.
   - Press `Q` to stop early.
   - Samples are automatically rejected if the face is too small (`< 80px`), blurry (Laplacian variance `< 80.0`), too dark (`< 40.0`), or too bright (`> 220.0`).
4. Valid sample embeddings are averaged, L2-normalized, and saved to `data/faces/<sanitized_name>.npy`.

### Batch Enrollment from Existing Captures
Place `.jpg` face images inside `data/captures/<person_name>/` and run:

```powershell
.\scripts\build_embeddings.ps1
```

Or with Command Prompt:

```bat
scripts\build_embeddings.bat
```

## Configuration

All parameters are defined in `config.py` (`AppConfig`):

| Parameter | Default | Description |
| --- | --- | --- |
| `camera_index` | `0` | OpenCV camera index |
| `frame_width` / `frame_height` | `640` / `480` | Capture resolution |
| `process_every_n_frames` | `2` | Recognition cadence for CPU efficiency |
| `max_faces` | `3` | Maximum faces detected per frame |
| `detection_confidence` | `0.5` | MediaPipe detection threshold |
| `similarity_threshold` | `0.5` | Minimum cosine similarity for `AUTHORIZED` |
| `gate_location` | `"Main Gate"` | Location label shown on the dashboard |
| `dashboard_host` / `dashboard_port` | `"127.0.0.1"` / `8088` | Local web dashboard address |

## Local Web Dashboard API

The embedded server in `src/local_dashboard.py` exposes:

- `GET /` — Live monitoring dashboard HTML page
- `GET /api/latest` — Metadata for the latest authorized recognition event
- `GET /api/events` — Rolling list (up to 25) of recent authorized events
- `GET /live.jpg` — Annotated live camera frame
- `GET /snapshot.jpg` — Latest authorized 4:3 snapshot
- `GET /captures/<file>` — Saved event thumbnail by filename

## Raspberry Pi Deployment

1. Copy or clone the repository onto the Raspberry Pi.
2. Create a Python virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_models.py
python main.py
```

The baseline settings in `config.py` (`640x480`, `process_every_n_frames = 2`, `max_faces = 3`) are already tuned for edge CPU execution.

## Running Unit Tests

```powershell
python -m unittest discover -s tests -v
```
