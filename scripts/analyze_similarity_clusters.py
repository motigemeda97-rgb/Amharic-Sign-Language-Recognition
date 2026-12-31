
from pathlib import Path
from collections import defaultdict
import re
import csv

# Project paths
ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "near_duplicate_report.txt"
OUTPUT = ROOT / "similarity_clusters.csv"

# Only analyze exact perceptual-hash matches
TARGET_DISTANCE = 0

# Union-Find data structures
parent = {}
rank = {}


def find(x):
    if x not in parent:
        parent[x] = x
        rank[x] = 0

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


# Check report
if not REPORT.exists():
    raise FileNotFoundError(
        f"Near-duplicate report not found: {REPORT}"
    )


# Example:
# Distance:  0 | train/He504.jpg <-> val/He503.jpg

pattern = re.compile(
    r"^Distance:\s+(\d+)\s+\|\s+"
    r"(\w+)/(.+?)\s+<->\s+(\w+)/(.+)$"
)

total_pairs = 0

# Read report using UTF-16 encoding
with REPORT.open("r", encoding="utf-16") as file:

    for line in file:

        match = pattern.match(line.strip())

        if not match:
            continue

        distance = int(match.group(1))

        if distance != TARGET_DISTANCE:
            continue

        split_a = match.group(2)
        name_a = match.group(3)

        split_b = match.group(4)
        name_b = match.group(5)

        image_a = f"{split_a}/{name_a}"
        image_b = f"{split_b}/{name_b}"

        union(image_a, image_b)

        total_pairs += 1


# Build similarity clusters
clusters = defaultdict(list)

for image in parent:
    clusters[find(image)].append(image)


# Keep clusters containing multiple images
clusters = [
    sorted(images)
    for images in clusters.values()
    if len(images) > 1
]

clusters.sort(
    key=lambda group: (-len(group), group[0])
)


# Find clusters spanning multiple splits
cross_split_clusters = []

for group in clusters:

    splits = sorted({
        image.split("/")[0]
        for image in group
    })

    if len(splits) > 1:
        cross_split_clusters.append((group, splits))


# Calculate statistics
unique_images = sum(
    len(group)
    for group, _ in cross_split_clusters
)


# Display results
print("\n========== SIMILARITY CLUSTER REPORT ==========")

print("Similarity distance:", TARGET_DISTANCE)
print("Distance-zero pairs:", total_pairs)
print("Total similarity clusters:", len(clusters))
print(
    "Clusters spanning multiple splits:",
    len(cross_split_clusters)
)
print("Images in cross-split clusters:", unique_images)


print("\n========== LARGEST CROSS-SPLIT CLUSTERS ==========")

for index, (group, splits) in enumerate(
    cross_split_clusters[:20],
    start=1
):

    print(f"\nCluster {index}")
    print("Images:", len(group))
    print("Splits:", ", ".join(splits))

    for image in group[:15]:
        print("  ", image)

    if len(group) > 15:
        print("   ... and", len(group) - 15, "more")


# Export cross-split clusters to CSV
with OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "cluster_id",
        "image",
        "split",
        "cluster_size"
    ])

    for index, (group, _) in enumerate(
        cross_split_clusters,
        start=1
    ):

        for image in group:

            split = image.split("/")[0]

            writer.writerow([
                index,
                image,
                split,
                len(group)
            ])


print("\nCSV saved to:", OUTPUT)

print("\n========== IMPORTANT NOTES ==========")
print(
    "A similarity cluster is not proof of a shared recording session."
)
print(
    "Perceptual-hash matches are signals for further investigation."
)
print(
    "No images were moved, deleted, or modified."
)
