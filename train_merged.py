from ultralytics import YOLO
import torch

# Load YOLO26s (small) — ~9M params vs nano's 2.7M, much better capacity for 12 classes
model = YOLO("ai_models/best.pt")
# Updated device selection for CUDA, MPS (Mac), or CPU
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")
# Train on the merged dataset (eating-person + Infocomm project + cellphone + smoking)
results = model.train(
    data="merged-dataset/data.yaml",
    epochs=150,           # mAP50-95 converges slower than mAP50 — need more room
    imgsz=1280,           # ★ MAX RESOLUTION: 1280 for tightest possible box regression
    device=device,        # using the device detected above 
    batch=8,             # large batch at 1280px — needs ~40GB+ VRAM (reduce to 16 if OOM)
    workers=8,            # more CPU threads for faster data loading on server
    cache="ram",          # cache images in RAM (not disk) — faster on server with plenty of memory
    amp=True,             # mixed-precision training — 2x faster, half the VRAM for activations
    optimizer="AdamW",
    lr0=0.0005,           # lower LR — unfrozen backbone needs gentler updates to avoid forgetting
    lrf=0.005,            # final LR = lr0 * 0.005 — finer convergence at tail end
    cos_lr=True,          # cosine annealing — smoother decay than step
    warmup_epochs=5,      # longer warmup stabilizes unfrozen backbone early on
    weight_decay=0.0005,  # explicit L2 regularization
    freeze=0,             # ★ NO freeze — 7.5k images is enough for full fine-tuning
    nbs=64,               # nominal batch size — auto-scales LR relative to this
    mixup=0.1,            # reduced: too much mixup hurts box localization (bad for mAP50-95)
    copy_paste=0.15,      # boosted for rare classes (Vape, Cigarette, cellphone)
    close_mosaic=15,      # turn off mosaic earlier for cleaner final-phase convergence
    patience=30,          # more patience — mAP50-95 plateaus then improves in late epochs
    dropout=0.15,         # slightly more dropout — compensates for unfrozen backbone
    label_smoothing=0.01, # ★ NEW: softens class targets, improves calibration & mAP50-95
    degrees=15.0,         # moderate rotation — helps orientation-invariant detection
    scale=0.5,            # ★ FIX: 0.9 was destroying small objects; 0.5 is standard
    translate=0.15,       # translation augmentation — helps detect partially-visible objects
    flipud=0.1,           # vertical flip for fall-like scenarios
    hsv_h=0.02,           # hue jitter — lighting robustness
    hsv_s=0.75,           # saturation jitter — handles varied camera quality
    hsv_v=0.45,           # value/brightness jitter — indoor/outdoor adaptation
)

print("Training complete! Your merged model is saved in the runs/ folder.")
