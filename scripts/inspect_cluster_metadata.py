
from pathlib import Path
import csv
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "similarity_clusters.csv"

TARGET_CLUSTERS = [12, 17]

print("\n========== ORIGINAL XML METADATA ==========")

with CSV_FILE.open("r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        cluster_id = int(row["cluster_id"])

        if cluster_id not in TARGET_CLUSTERS:
            continue

        image_name = Path(row["image"]).name
        split = row["split"]

        # Validation images originated from the original train folder.
        xml_folder = "test" if split == "test" else "train"

        xml_path = ROOT / xml_folder / (
            Path(image_name).stem + ".xml"
        )

        print(f"\nCluster: {cluster_id}")
        print("Image:", image_name)
        print("Current split:", split)
        print("XML lookup folder:", xml_folder)

        if not xml_path.exists():
            print("XML: NOT FOUND")
            continue

        try:
            annotation = ET.parse(xml_path).getroot()

            print(
                "Source folder:",
                annotation.findtext("folder", "Unknown")
            )

            print(
                "Original source path:",
                annotation.findtext("path", "Unknown")
            )

            print(
                "Object labels:",
                [
                    obj.findtext("name", "Unknown")
                    for obj in annotation.findall("object")
                ]
            )

        except ET.ParseError as error:
            print("XML parsing error:", error)

print("\n========== END OF METADATA AUDIT ==========")
