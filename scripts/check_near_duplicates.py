
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "yolo_dataset" / "images"

SPLITS = ["train", "val", "test"]

# Smaller distance means more visually similar.
# We will inspect suspicious pairs rather than automatically delete anything.
SIMILARITY_THRESHOLD = 8


def calculate_phash(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))

    dct = cv2.dct(np.float32(resized))
    low_frequency = dct[:8, :8]

    values = low_frequency.flatten()
    median = np.median(values[1:])

    bits = values > median

    result = 0

    for bit in bits:
        result = (result << 1) | int(bit)

    return result


def hamming_distance(hash1, hash2):
    return bin(hash1 ^ hash2).count("1")


def load_images():
    image_hashes = {}

    for split in SPLITS:
        folder = DATASET_DIR / split

        if not folder.exists():
            raise FileNotFoundError(folder)

        print(f"Reading {split} images...")

        for image_path in sorted(folder.glob("*.jpg")):
            image_hashes[str(image_path)] = {
                "split": split,
                "hash": calculate_phash(image_path),
            }

    return image_hashes


def main():
    image_hashes = load_images()

    print("\nTotal images:", len(image_hashes))
    print("\nChecking image similarity...")

    suspicious_pairs = []

    items = list(image_hashes.items())

    for (path1, info1), (path2, info2) in combinations(items, 2):
        distance = hamming_distance(
            info1["hash"],
            info2["hash"],
        )

        if distance <= SIMILARITY_THRESHOLD:
            suspicious_pairs.append((
                distance,
                info1["split"],
                Path(path1).name,
                info2["split"],
                Path(path2).name,
            ))

    suspicious_pairs.sort()

    print("\n========== SIMILAR IMAGE REPORT ==========")

    if not suspicious_pairs:
        print("No suspicious pairs found at this threshold.")
    else:
        for distance, split1, name1, split2, name2 in suspicious_pairs:
            print(
                f"Distance: {distance:2d} | "
                f"{split1}/{name1} <-> "
                f"{split2}/{name2}"
            )

    cross_split = [
        pair for pair in suspicious_pairs
        if pair[1] != pair[3]
    ]

    print("\nTotal suspicious pairs:", len(suspicious_pairs))
    print("Cross-split suspicious pairs:", len(cross_split))

    print(
        "\nImportant: Similarity is a warning for manual review, "
        "not proof of data leakage."
    )


if __name__ == "__main__":
    main()
