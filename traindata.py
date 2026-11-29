import os
import shutil
from pathlib import Path
from ultralytics import YOLO

# 1. Paths to your dataset
data_dir = Path("")

for split in ["Training", "Validation", "Testing"]:
    split_dir = data_dir / split / split
    if not split_dir.exists():
        continue
        
    print(f"Sorting {split}...")
    
    # Create the class folders
    (split_dir / "smoking").mkdir(exist_ok=True)
    (split_dir / "notsmoking").mkdir(exist_ok=True)
    
    # Move files into their respective folders based on the filename
    for file_path in split_dir.glob("*.jpg"):
        if file_path.name.startswith("smoking"):
            shutil.move(str(file_path), str(split_dir / "smoking" / file_path.name))
        elif file_path.name.startswith("notsmoking"):
            shutil.move(str(file_path), str(split_dir / "notsmoking" / file_path.name))

print("Dataset sorted! Starting training...")

# 2. Train the Image Classification model
# Make sure to include the '-cls' suffix!
model = YOLO("yolo26n-cls.pt") 

results = model.train(
    data=str(data_dir),
    epochs=50,
    imgsz=416,
    device="mps"  # Or "mps" if you are on an M1/M2/M3 Mac
)
