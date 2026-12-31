
from pathlib import Path
from collections import defaultdict, Counter
import re
import shutil
import csv

import numpy as np
import yaml

from sklearn.model_selection import StratifiedGroupKFold


# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "yolo_dataset"
REPORT = ROOT / "near_duplicate_report.txt"
OUTPUT = ROOT / "yolo_dataset_grouped"

RANDOM_STATE = 42
N_SPLITS = 10

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# 2. SAFETY CHECKS
# ==========================================

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE}")

if not REPORT.exists():
    raise FileNotFoundError(f"Report not found: {REPORT}")

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Nothing was overwritten. Choose another output folder."
    )

for split in ["train", "val", "test"]:
    if not (SOURCE / "images" / split).exists():
        raise FileNotFoundError(
            f"Missing image folder: {SOURCE / 'images' / split}"
        )

    if not (SOURCE / "labels" / split).exists():
        raise FileNotFoundError(
            f"Missing label folder: {SOURCE / 'labels' / split}"
        )


# ==========================================
# 3. UNION-FIND: CONNECT RELATED IMAGES
# ==========================================

parent = {}
rank = {}


def find(image):
    if image not in parent:
        parent[image] = image
        rank[image] = 0

    if parent[image] != image:
        parent[image] = find(parent[image])

    return parent[image]


def union(image_a, image_b):
    root_a = find(image_a)
    root_b = find(image_b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


# ==========================================
# 4. LOAD ALL IMAGES AND LABELS
# ==========================================

records = []

for split in ["train", "val", "test"]:

    image_folder = SOURCE / "images" / split
    label_folder = SOURCE / "labels" / split

    for image_path in sorted(image_folder.iterdir()):

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = label_folder / (image_path.stem + ".txt")

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing YOLO label: {label_path}"
            )

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            raise ValueError(
                f"Empty label file: {label_path}"
            )

        class_ids = []

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid YOLO annotation: {label_path}"
                )

            class_ids.append(int(parts[0]))

        # Use the most common class for stratification.
        class_id = Counter(class_ids).most_common(1)[0][0]

        relative_path = f"{split}/{image_path.name}"

        records.append({
            "relative_path": relative_path,
            "image_path": image_path,
            "label_path": label_path,
            "class_id": class_id
        })

if not records:
    raise ValueError("No images were found.")

print("\n========== DATASET INVENTORY ==========")
print("Total images:", len(records))


# ==========================================
# 5. READ DISTANCE-ZERO PAIRS
# ==========================================

pattern = re.compile(
    r"^Distance:\s+(\d+)\s+\|\s+"
    r"(\w+)/(.+?)\s+<->\s+(\w+)/(.+)$"
)

distance_zero_pairs = 0

with REPORT.open("r", encoding="utf-16") as file:

    for line in file:

        match = pattern.match(line.strip())

        if not match:
            continue

        distance = int(match.group(1))

        if distance != 0:
            continue

        split_a = match.group(2)
        name_a = match.group(3)

        split_b = match.group(4)
        name_b = match.group(5)

        image_a = f"{split_a}/{name_a}"
        image_b = f"{split_b}/{name_b}"

        union(image_a, image_b)

        distance_zero_pairs += 1


# ==========================================
# 6. BUILD GROUP IDs FOR EVERY IMAGE
# ==========================================

groups_by_root = defaultdict(list)

for record in records:

    relative_path = record["relative_path"]

    root = find(relative_path)

    groups_by_root[root].append(relative_path)

image_to_group = {}

for group_number, (root, images) in enumerate(
    groups_by_root.items()
):

    for image in images:
        image_to_group[image] = group_number


group_ids = np.array([
    image_to_group[record["relative_path"]]
    for record in records
])

labels = np.array([
    record["class_id"]
    for record in records
])

X = np.zeros((len(records), 1))


# ==========================================
# 7. STRATIFIED GROUP SPLITTING
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_assignment = np.full(len(records), -1)

for fold_number, (_, test_indices) in enumerate(
    splitter.split(X, labels, group_ids)
):

    fold_assignment[test_indices] = fold_number


if np.any(fold_assignment == -1):
    raise RuntimeError("Some images were not assigned to a fold.")

# Fold 0 = test
# Fold 1 = validation
# Folds 2-9 = training

split_names = []

for fold in fold_assignment:

    if fold == 0:
        split_names.append("test")

    elif fold == 1:
        split_names.append("val")

    else:
        split_names.append("train")


# ==========================================
# 8. VERIFY GROUP ISOLATION
# ==========================================

group_splits = defaultdict(set)

for record, split in zip(records, split_names):

    group_id = image_to_group[record["relative_path"]]

    group_splits[group_id].add(split)


overlapping_groups = {
    group_id: splits
    for group_id, splits in group_splits.items()
    if len(splits) > 1
}

if overlapping_groups:
    raise RuntimeError(
        f"Group leakage detected: {len(overlapping_groups)} groups"
    )


# ==========================================
# 9. CREATE OUTPUT DATASET
# ==========================================

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


split_counts = Counter()
class_counts = defaultdict(Counter)

with (OUTPUT / "group_split_manifest.csv").open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "class_id",
        "group_id",
        "new_split",
        "old_split"
    ])

    for record, new_split in zip(records, split_names):

        image_path = record["image_path"]
        label_path = record["label_path"]

        new_image = OUTPUT / "images" / new_split / image_path.name
        new_label = OUTPUT / "labels" / new_split / label_path.name

        shutil.copy2(image_path, new_image)
        shutil.copy2(label_path, new_label)

        old_split = record["relative_path"].split("/")[0]
        group_id = image_to_group[record["relative_path"]]

        split_counts[new_split] += 1
        class_counts[new_split][record["class_id"]] += 1

        writer.writerow([
            image_path.name,
            record["class_id"],
            group_id,
            new_split,
            old_split
        ])


# ==========================================
# 10. WRITE YOLO CONFIGURATION
# ==========================================

config_path = SOURCE / "data.yaml"

with config_path.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

config["path"] = OUTPUT.as_posix()
config["train"] = "images/train"
config["val"] = "images/val"
config["test"] = "images/test"

with (OUTPUT / "data.yaml").open(
    "w",
    encoding="utf-8"
) as file:

    yaml.safe_dump(
        config,
        file,
        sort_keys=False,
        allow_unicode=True
    )


# ==========================================
# 11. FINAL REPORT
# ==========================================

print("\n========== GROUP SPLIT REPORT ==========")

print("Total images:", len(records))
print("Distance-zero pairs:", distance_zero_pairs)
print("Total image groups:", len(groups_by_root))

print("\nSplit counts:")

for split in ["train", "val", "test"]:

    count = split_counts[split]

    percentage = count / len(records) * 100

    print(
        f"{split}: {count} images "
        f"({percentage:.2f}%)"
    )

print("\nClass distribution:")

all_classes = sorted(set(labels.tolist()))

for class_id in all_classes:

    print(
        f"Class {class_id}: "
        f"train={class_counts['train'][class_id]}, "
        f"val={class_counts['val'][class_id]}, "
        f"test={class_counts['test'][class_id]}"
    )

print("\nGroups crossing splits:", len(overlapping_groups))

print("\nOutput folder:", OUTPUT)
print("Manifest:", OUTPUT / "group_split_manifest.csv")
print("YOLO config:", OUTPUT / "data.yaml")

print("\nNo original images or labels were modified.")
print("========== FINISHED ==========")
