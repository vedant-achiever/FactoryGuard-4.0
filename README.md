# FactoryGuard 4.0 — Build 2036: Manufacturing Renaissance

**Team:** `Crazy_Tech`  
**Challenge Theme:** *Manufacturing Renaissance* (`Industry 4.0 · Robotics · Supply Chain`)

An end-to-end **Smart Factory Intelligence, Touchless Robotics HMI, Worker Safety & Quality Inspection** platform that unifies all AI models, computer vision pipelines, sample assets, and training workflows in this repository.

---

## How FactoryGuard 4.0 Solves the Hackathon Requirements

| Hackathon Pillar | Implementation in This Project | Model / File Used |
| --- | --- | --- |
| **Smart Factory Intelligence & Worker Safety** | Real-time 17-keypoint pose estimation tracks spine inclination (`> 35°` ergonomic strain warning, `> 60°` critical fall alert) and engages emergency cobot E-STOP. | `detect_fall.py`, `ai_models/yolo26n-pose.pt`, `Images/fall_img_1..3.png` |
| **Computer-Vision Quality Inspection** | Cleanroom contamination detection flags unauthorized `food` and `drink` in production zones while cross-verifying worker presence (`person`). | `ai_models/Eatingfood.pt` |
| **Predictive Maintenance & Hazmat Safety** | Fuses person ROIs from `detect_fall.py` and `Eatingfood.pt` into `smoking-nosmoking.pt` for fire-hazard smoking classification, plus ergonomic strain & phone-distraction tracking. | `ai_models/smoking-nosmoking.pt`, `ai_models/yolo26n.pt` (`object.py`) |
| **Industrial Robotics & Touchless HMI** | MediaPipe 21-point hand landmarks teleoperate a 2D Cobot Digital Twin (`X/Y` target in mm + pinch-controlled gripper aperture `%`) and engage touchless `FIST E-STOP` (no AR filters). | `ai_models/hand_landmarker.task` |
| **Next-Gen Supply Chain Gating** | Computes live OEE %, Safety Score, Batch Quality Integrity %, and Supply Chain Gate (`RELEASED`, `QA_HOLD`, `QUARANTINE_STOP`) with exportable JSON shift audit reports. | `factory_engine.py`, `app.py`, `templates/dashboard.html` |

---

## Project Structure

```text
computervision-main/
├── app.py                      # FactoryGuard 4.0 Web Command Center (HTTP + MJPEG server)
├── factory_engine.py           # Unified 5-model Industry 4.0 inference & telemetry engine
├── templates/
│   └── dashboard.html          # Dark Industry 4.0 UI with Cobot Digital Twin & live KPIs
├── detect_fall.py              # Standalone YOLO pose-based fall detection (17 COCO keypoints)
├── handtrackfilter.py          # Standalone MediaPipe HandLandmarker + 22 AR filters
├── object.py                   # Standalone YOLO video/webcam object & phone detection
├── train_food.py               # YOLO nano training pipeline for food/drink detection
├── train_merged.py             # High-res (1280px) multi-class YOLO fine-tuning pipeline
├── traindata.py                # Dataset sorter & YOLO image classification trainer (smoking)
├── ai_models/
│   ├── Eatingfood.pt           # Trained YOLO detector (`drink`, `food`, `person`) (42 MB)
│   ├── smoking-nosmoking.pt    # Trained YOLO classifier (`notsmoking`, `smoking`) (3.0 MB)
│   ├── yolo26n-pose.pt         # YOLO26n Pose estimator (17 keypoints) (7.5 MB)
│   ├── yolo26n.pt              # YOLO26n COCO object detector (5.3 MB)
│   └── hand_landmarker.task    # MediaPipe Tasks HandLandmarker bundle (7.5 MB, gitignored)
├── Images/
│   ├── fall_img_1.png          # Sample indoor fall sequence frame 1 (640x480 RGB PNG, 347 KB)
│   ├── fall_img_2.png          # Sample indoor fall sequence frame 2 (640x480 RGB PNG, 331 KB)
│   └── fall_img_3.png          # Sample indoor fall sequence frame 3 (640x480 RGB PNG, 321 KB)
├── pyrightconfig.json          # Pyright/Pylance virtual environment configuration
└── .gitignore                  # Git ignore rules for venvs, runs, datasets, media, and *.task
```

---

## Quick Start

### 1. Activate Virtual Environment

```bash
source .venv/bin/activate
```

Dependencies used across the project: `ultralytics`, `torch`, `opencv-python`, `numpy`, `mediapipe` (standard library `http.server` powers the web dashboard — no extra web framework required).

### 2. Launch the FactoryGuard 4.0 Web Command Center

```bash
python3 app.py --port 8080 --source demo
```

Then open `http://127.0.0.1:8080` in your browser.

- **Demo Frames (`Images/`)**: Loops `Images/fall_img_1.png`, `fall_img_2.png`, and `fall_img_3.png` out of the box (no webcam required).
- **Live Webcam**: Switch to `Live Webcam` from the UI (or pass `--source webcam`).
- **Upload Test Image**: Drop any image (eating/drinking, smoking, phone usage, hand gestures, or fall posture) to run all 5 models on it live.
- **Export Audit Report**: Click `Export JSON Audit` (`/api/report`) to download a timestamped compliance & OEE report.

### 3. Run the Unified OpenCV HUD Directly (Optional)

```bash
python3 factory_engine.py demo   # Runs on Images/ sequence
python3 factory_engine.py 0      # Runs on webcam 0
```

---

## Complete File Reference

### Unified Platform Files

- **`factory_engine.py`**: Defines `FactoryGuardEngine`, `EngineConfig`, `TelemetrySnapshot`, and `AlertEvent`. Automatically selects `cuda` -> `mps` -> `cpu`, centers the pipeline on `detect_fall.py` (`yolo26n-pose.pt`), `ai_models/Eatingfood.pt`, and `ai_models/smoking-nosmoking.pt` (fusing person ROIs across pose and food models), includes `object.py` asset/phone detection and pure touchless hand landmarks (`is_fist`, `get_hand_circle`) without AR filters, and computes OEE %, Safety Score, Batch Quality %, Cobot Digital Twin coordinates, and Supply Chain Gate status.
- **`app.py`**: Multithreaded HTTP + MJPEG streaming server (`StreamManager` + `ThreadingHTTPServer`) exposing `/`, `/video_feed`, `/api/snapshot.jpg`, `/api/telemetry`, `/api/config`, `/api/source`, `/api/upload`, `/api/reset`, and `/api/report`.
- **`templates/dashboard.html`**: Single-page control center with live inspection video feed, per-model toggles highlighting the 3 core models, HTML5 Canvas 2D Cobot Digital Twin, KPI cards, and live alert feed.

### Standalone Inference Scripts

- **`detect_fall.py`**: Uses `ai_models/yolo26n-pose.pt` to track 17 COCO keypoints and trigger a 2-second `"FALL DETECTED!"` alert when spine inclination exceeds `60.0°`. Accepts an optional CLI source (`python3 detect_fall.py 0` or a video/image path).
- **`handtrackfilter.py`**: Uses MediaPipe Tasks `HandLandmarker` (`RunningMode.VIDEO`, `ai_models/hand_landmarker.task` with auto-download via `ensure_hand_landmarker_model()`) to track up to 2 hands and apply 22 circular/two-hand mesh filters (`Doctor Strange`, `Bee Hive`, `Yellow Cartoon`, `Manga`, `Ghibli Inspired`, `Sci-fi Anime`, `Classic Anime`, `Neon Nostalgia`, `Picasso`, `Van Gogh`, `Pirates`, `Cyborgs`, `War Zone`, `Zombies`, `Mythic`, `Wild West`, `Blocky`, `Super Hero`, `Golden Hour`, `K-pop`, `Football`, `Animation`). Controls: closed fist / `f` / `n` / `Space` (next filter), `p` (previous), `d` (toggle skeleton overlay), `q` (quit).
- **`object.py`**: Runs Ultralytics prediction using `ai_models/mobile_using_model.pt` if present, otherwise `ai_models/yolo26n.pt`, on `Video1.mp4` (if present), webcam `0`, or a CLI-supplied path.

### Model Training & Dataset Pipelines

- **`train_food.py`**: Fine-tunes `ai_models/yolo26n.pt` on `dataset2[foodeating]/data.yaml` (`epochs=50`, `imgsz=416`, `device="mps"`), producing `ai_models/Eatingfood.pt`.
- **`train_merged.py`**: High-resolution (`imgsz=1280`, `epochs=150`, `AdamW`, `cos_lr=True`, `amp=True`) multi-class fine-tuning script for `merged-dataset/data.yaml` across eating, Infocomm, cellphone, and smoking classes.
- **`traindata.py`**: Organizes `Training/`, `Validation/`, and `Testing/` images into `smoking/` and `notsmoking/` folders and trains `yolo26n-cls.pt` (`epochs=50`, `imgsz=416`, `device="mps"`), producing `ai_models/smoking-nosmoking.pt`.

### Pre-trained Models (`ai_models/`), Assets (`Images/`), & Config

- `ai_models/Eatingfood.pt` (42 MB) — `detect`: `{0: 'drink', 1: 'food', 2: 'person'}`
- `ai_models/smoking-nosmoking.pt` (3.0 MB) — `classify`: `{0: 'notsmoking', 1: 'smoking'}`
- `ai_models/yolo26n-pose.pt` (7.5 MB) — `pose`: 17 COCO keypoints
- `ai_models/yolo26n.pt` (5.3 MB) — `detect`: 80 COCO classes (`person`, `cell phone`, `bottle`, `cup`, etc.)
- `ai_models/hand_landmarker.task` (7.5 MB) — MediaPipe 21-landmark hand tracker
- `Images/fall_img_1.png`, `fall_img_2.png`, `fall_img_3.png` (`640x480` RGB PNGs) — 3-frame indoor sequence showing upright stance transitioning to crouched/fall posture.
- `pyrightconfig.json` & `.gitignore` — Editor venv configuration and git exclusion rules (`runs/`, `.venv/`, `*.task`, `*.mp4`, datasets).
# FactoryGuard-4.0
