
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import random
import shutil
import yaml

ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "train"
TEST_DIR = ROOT / "test"
OUTPUT_DIR = ROOT / "yolo_dataset"

RANDOM_SEED = 42
VALIDATION_RATIO = 0.2

CLASS_NAMES = [
    "CHE", "che", "gne", "ha", "he", "hhe",
    "ke", "le", "me", "ne", "qe",
]

CLASS_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


def read_annotation(xml_path):
    root = ET.parse(xml_path).getroot()

    image_name = root.findtext("filename")

    if not image_name or Path(image_name).name != image_name:
        raise ValueError(f"Invalid image filename in {xml_path}")

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {xml_path}")

    objects = []

    for obj in root.findall("object"):
        class_name = obj.findtext("name")

        if class_name not in CLASS_TO_ID:
            raise ValueError(
                f"Unknown class {class_name} in {xml_path}"
            )

        box = obj.find("bndbox")

        xmin = int(box.findtext("xmin"))
        ymin = int(box.findtext("ymin"))
        xmax = int(box.findtext("xmax"))
        ymax = int(box.findtext("ymax"))

        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            raise ValueError(f"Invalid bounding box: {xml_path}")

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        objects.append((
            CLASS_TO_ID[class_name],
            x_center,
            y_center,
            box_width,
            box_height,
        ))

    if not objects:
        raise ValueError(f"No annotated objects in {xml_path}")

    return image_name, objects


def prepare_split(source_dir, split_name, annotations):
    image_dir = OUTPUT_DIR / "images" / split_name
    label_dir = OUTPUT_DIR / "labels" / split_name

    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    seen_names = set()
    class_counts = Counter()

    for xml_path in annotations:
        image_name, objects = read_annotation(xml_path)

        if image_name in seen_names:
            raise ValueError(
                f"Duplicate image filename in {split_name}: {image_name}"
            )

        seen_names.add(image_name)

        source_image = source_dir / image_name

        if not source_image.is_file():
            raise FileNotFoundError(source_image)

        destination_image = image_dir / image_name
        destination_label = (
            label_dir / f"{Path(image_name).stem}.txt"
        )

        shutil.copy2(source_image, destination_image)

        with destination_label.open("w", encoding="utf-8") as file:
            for class_id, xc, yc, bw, bh in objects:
                file.write(
                    f"{class_id} {xc:.6f} {yc:.6f} "
                    f"{bw:.6f} {bh:.6f}\n"
                )
                class_counts[CLASS_NAMES[class_id]] += 1

    # Verify that every image has a label and vice versa.
    images = list(image_dir.iterdir())
    labels = list(label_dir.glob("*.txt"))

    if len(images) != len(labels):
        raise RuntimeError(
            f"Image/label count mismatch in {split_name}"
        )

    for label_path in labels:
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label: {label_path}")

            class_id = int(parts[0])

            if class_id not in range(len(CLASS_NAMES)):
                raise ValueError(f"Invalid class ID: {label_path}")

            values = [float(value) for value in parts[1:]]

            if not all(0 <= value <= 1 for value in values):
                raise ValueError(f"Invalid normalized coordinates: {label_path}")

    return len(images), class_counts


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Refusing to overwrite existing data."
        )

    train_xml = sorted(TRAIN_DIR.glob("*.xml"))
    test_xml = sorted(TEST_DIR.glob("*.xml"))

    if not train_xml or not test_xml:
        raise RuntimeError("Training or test annotations are missing.")

    random.Random(RANDOM_SEED).shuffle(train_xml)

    validation_count = round(
        len(train_xml) * VALIDATION_RATIO
    )

    validation_xml = train_xml[:validation_count]
    training_xml = train_xml[validation_count:]

    # Check filenames across all splits before copying.
    all_names = set()

    for xml_path in train_xml + test_xml:
        image_name, _ = read_annotation(xml_path)

        if image_name in all_names:
            raise ValueError(
                f"Image appears more than once: {image_name}"
            )

        all_names.add(image_name)

    # Create output only after preflight checks.
    OUTPUT_DIR.mkdir(parents=True)

    try:
        results = {}

        for split_name, source_dir, annotations in [
            ("train", TRAIN_DIR, training_xml),
            ("val", TRAIN_DIR, validation_xml),
            ("test", TEST_DIR, test_xml),
        ]:
            print(f"\nPreparing {split_name}...")
            results[split_name] = prepare_split(
                source_dir,
                split_name,
                annotations,
            )

        dataset_config = {
            "path": str(OUTPUT_DIR.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {
                index: name
                for index, name in enumerate(CLASS_NAMES)
            },
        }

        with (OUTPUT_DIR / "data.yaml").open(
            "w", encoding="utf-8"
        ) as file:
            yaml.safe_dump(
                dataset_config,
                file,
                sort_keys=False,
                allow_unicode=True,
            )

    except Exception:
        shutil.rmtree(OUTPUT_DIR)
        raise

    print("\n========== DATASET REPORT ==========")

    for split_name, (image_count, counts) in results.items():
        print(f"\n{split_name.upper()}")
        print("Images:", image_count)
        print("Objects:", sum(counts.values()))

        for class_name in CLASS_NAMES:
            print(f"  {class_name}: {counts[class_name]}")

    print("\nDataset preparation completed successfully!")
    print("Classes:", len(CLASS_NAMES))
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
