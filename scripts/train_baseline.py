from pathlib import Path
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "yolo_dataset_grouped" / "data.yaml"
MODEL_PATH = ROOT / "yolo11n.pt"
RESULTS_DIR = ROOT / "results"

# Verify required files
assert DATASET.exists(), f"Dataset not found: {DATASET}"
assert MODEL_PATH.exists(), f"Model not found: {MODEL_PATH}"

print("Dataset:", DATASET)
print("Pretrained model:", MODEL_PATH)
print("Output directory:", RESULTS_DIR)

# Load pretrained YOLO11n
model = YOLO(str(MODEL_PATH))

# Train baseline model
results = model.train(
    data=str(DATASET),
    epochs=5,
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    project=str(RESULTS_DIR),
    name="baseline_yolo11n",
    exist_ok=False,
    pretrained=True,
    plots=True,
    verbose=True
)

print("\nBASELINE TRAINING FINISHED!")
print("Results saved in:", results.save_dir)
print("Best model:", Path(results.save_dir) / "weights" / "best.pt")
