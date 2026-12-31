
from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "similarity_clusters.csv"
IMAGE_ROOT = ROOT / "yolo_dataset" / "images"
OUTPUT = ROOT / "cross_split_cluster_samples.jpg"

TARGET_CLUSTERS = [12, 17]

CELL_W = 240
CELL_H = 270
COLUMNS = 4

selected = []

with CSV_FILE.open("r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if int(row["cluster_id"]) in TARGET_CLUSTERS:
            selected.append(row)

if not selected:
    raise ValueError("No matching clusters found in CSV.")

rows = (len(selected) + COLUMNS - 1) // COLUMNS

sheet = 255 * __import__("numpy").ones(
    (rows * CELL_H, COLUMNS * CELL_W, 3),
    dtype="uint8"
)

for index, item in enumerate(selected):
    relative_path = Path(item["image"])
    image_path = IMAGE_ROOT / relative_path

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    h, w = image.shape[:2]

    scale = min(
        (CELL_W - 20) / w,
        (CELL_H - 55) / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    x = (index % COLUMNS) * CELL_W
    y = (index // COLUMNS) * CELL_H

    offset_x = x + (CELL_W - new_w) // 2
    offset_y = y + 45 + (CELL_H - 55 - new_h) // 2

    sheet[
        offset_y:offset_y + new_h,
        offset_x:offset_x + new_w
    ] = resized

    label = (
        f"Cluster {item['cluster_id']} | "
        f"{item['split']}"
    )

    filename = relative_path.name

    cv2.putText(
        sheet,
        label,
        (x + 8, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1
    )

    cv2.putText(
        sheet,
        filename,
        (x + 8, y + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 0, 0),
        1
    )

cv2.imwrite(str(OUTPUT), sheet)

print("Contact sheet created:")
print(OUTPUT)
print("Images included:", len(selected))
print("Clusters inspected:", TARGET_CLUSTERS)
