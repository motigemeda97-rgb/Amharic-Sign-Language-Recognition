from pathlib import Path
from collections import deque

import cv2
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "baseline_yolo11n" / "weights" / "best.pt"

# Settings
CONFIDENCE_THRESHOLD = 0.30
SMOOTHING_FRAMES = 10
IMAGE_SIZE = 320

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Loading trained YOLO11n model...")
model = YOLO(str(MODEL_PATH))

print("Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

# Store recent confidence scores
confidence_history = deque(maxlen=SMOOTHING_FRAMES)

previous_class = None

print("Real-time sign detection started!")
print("Press Q to exit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Run YOLO detection
        result = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )[0]

        # Find the highest-confidence detection
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            best_index = int(boxes.conf.argmax().item())

            box = boxes[best_index]
            confidence = float(box.conf.item())
            class_id = int(box.cls.item())
            class_name = model.names[class_id]

            # Reset history when the predicted class changes
            if class_name != previous_class:
                confidence_history.clear()
                previous_class = class_name

            confidence_history.append(confidence)

            # Calculate moving average
            smoothed_confidence = (
                sum(confidence_history) / len(confidence_history)
            )

            # Bounding box coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 180),
                2
            )

            # Display smoothed confidence
            label = (
                f"{class_name} "
                f"{smoothed_confidence * 100:.1f}%"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 180),
                2
            )

        else:
            # No detection: clear old confidence values
            confidence_history.clear()
            previous_class = None

            cv2.putText(
                frame,
                "No sign detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Amharic Sign Language - Live Detection", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Live detection stopped.")
