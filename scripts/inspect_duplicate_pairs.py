from pathlib import Path
import hashlib
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = ROOT / "yolo_dataset" / "images"

pairs = [
    ("train", "He504.jpg", "val", "He503.jpg"),
    ("train", "He507.jpg", "test", "He502.jpg"),
    ("train", "He526.jpg", "val", "He527.jpg"),
]

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 15))

for i, (split_a, file_a, split_b, file_b) in enumerate(pairs):
    path_a = IMAGE_ROOT / split_a / file_a
    path_b = IMAGE_ROOT / split_b / file_b

    image_a = cv2.imread(str(path_a))
    image_b = cv2.imread(str(path_b))

    if image_a is None or image_b is None:
        print("Could not load:", path_a, path_b)
        continue

    image_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB)
    image_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2RGB)

    axes[i, 0].imshow(image_a)
    axes[i, 0].set_title(f"{split_a}/{file_a}")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(image_b)
    axes[i, 1].set_title(f"{split_b}/{file_b}")
    axes[i, 1].axis("off")

    exact = sha256(path_a) == sha256(path_b)
    print(f"\nPair {i + 1}:")
    print("Exact file duplicate:", exact)

plt.tight_layout()
plt.show()