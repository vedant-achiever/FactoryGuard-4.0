import sys
from pathlib import Path
from ultralytics import YOLO

# Prefer custom mobile usage weights if present, else fall back to standard YOLO26n
model_path = Path("ai_models/mobile_using_model.pt")
if not model_path.exists():
    model_path = Path("ai_models/yolo26n.pt")

model = YOLO(str(model_path))

default_src = "Video1.mp4" if Path("Video1.mp4").exists() else 0
source = sys.argv[1] if len(sys.argv) > 1 else default_src

model.predict(
    source=source,
    show=True,
    device="mps",
    imgsz=416,
)
