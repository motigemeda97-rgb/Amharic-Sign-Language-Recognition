
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "yolo_dataset" / "images" / "train"
LABEL_DIR = ROOT / "yolo_dataset" / "labels" / "train"

CLASS_NAMES = [
    "CHE", "che", "gne", "ha", "he", "hhe",
    "ke", "le", "me", "ne", "qe",
]

random.seed(42)

images = list(IMAGE_DIR.glob("*.jpg"))
selected = random.sample(images, min(12, len(images)))

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for ax, image_path in zip(axes, selected):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    with label_path.open("r") as file:
        for line in file:
            class_id, xc, yc, bw, bh = map(float, line.split())

            x1 = int((xc - bw / 2) * width)
            y1 = int((yc - bh / 2) * height)
            x2 = int((xc + bw / 2) * width)
            y2 = int((yc + bh / 2) * height)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                3,
            )

            label = CLASS_NAMES[int(class_id)]

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2,
            )

    ax.imshow(image)
    ax.set_title(image_path.name)
    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

plt.tight_layout()
plt.show()
