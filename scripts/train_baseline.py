

from ultralytics import YOLO
from pathlib import Path

# 1. Project paths
DATASET = "yolo_dataset_grouped/data.yaml"
RESULTS_DIR = "results"

# 2. Load a small pretrained YOLO model
model = YOLO("yolo11n.pt")

# 3. Train the baseline model
results = model.train(
    data=DATASET,
    epochs=5,
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    project=RESULTS_DIR,
    name="baseline_yolo11n",
    exist_ok=False,
    pretrained=True,
    plots=True,
    verbose=True
)

print("\nBASELINE TRAINING FINISHED")
print("Results saved in:", results.save_dir)
