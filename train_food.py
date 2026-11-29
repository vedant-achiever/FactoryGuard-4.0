from ultralytics import YOLO

# 1. Load the model (using 'n' for nano object detection model)
model = YOLO("ai_models/yolo26n.pt") 

# 2. Train the model on the food dataset
results = model.train(
    data="dataset2[foodeating]/data.yaml",
    epochs=50,       # Increased from 20 to 50
    imgsz=416,       # Increased from 224 to 416
    device="mps"  # Uses the Mac's M-series GPU for faster training
)

print("Training complete! Your new food model is saved in the runs/ folder.")
