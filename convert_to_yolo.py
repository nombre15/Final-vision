from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "marine debris object detection"
TARGET = ROOT / "marine-debris-yolo"

SPLITS = {
    "train": "train",
    "valid": "val",
}

CLASS_MAP = {
    1: (0, "can"),
    2: (1, "foam"),
    3: (2, "plastic"),
    4: (3, "plastic bottle"),
    5: (4, "unknown"),
}


def yolo_line(category_id: int, bbox: list[float], image_width: int, image_height: int):
    if category_id not in CLASS_MAP:
        return None, "skipped_category"

    x, y, width, height = bbox
    x1 = max(0.0, float(x))
    y1 = max(0.0, float(y))
    x2 = min(float(image_width), float(x) + float(width))
    y2 = min(float(image_height), float(y) + float(height))

    if x2 <= x1 or y2 <= y1:
        return None, "invalid_box"

    clipped = x1 != x or y1 != y or x2 != x + width or y2 != y + height
    box_width = x2 - x1
    box_height = y2 - y1
    x_center = x1 + box_width / 2.0
    y_center = y1 + box_height / 2.0

    class_id = CLASS_MAP[category_id][0]
    line = (
        f"{class_id} "
        f"{x_center / image_width:.6f} "
        f"{y_center / image_height:.6f} "
        f"{box_width / image_width:.6f} "
        f"{box_height / image_height:.6f}"
    )
    return line, "clipped_box" if clipped else "ok"


def convert_split(source_split: str, target_split: str):
    source_dir = SOURCE / source_split
    image_target = TARGET / "images" / target_split
    label_target = TARGET / "labels" / target_split
    annotation_target = TARGET / "annotations"

    image_target.mkdir(parents=True, exist_ok=True)
    label_target.mkdir(parents=True, exist_ok=True)
    annotation_target.mkdir(parents=True, exist_ok=True)

    annotation_path = source_dir / "_annotations.coco.json"
    copied_annotation = annotation_target / f"instances_{target_split}.json"
    shutil.copy2(annotation_path, copied_annotation)

    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images_by_id = {image["id"]: image for image in data["images"]}
    labels_by_image_id = defaultdict(list)
    stats = Counter()

    for image in data["images"]:
        source_image = source_dir / image["file_name"]
        destination_image = image_target / image["file_name"]
        shutil.copy2(source_image, destination_image)
        stats["images"] += 1

    for annotation in data["annotations"]:
        image = images_by_id[annotation["image_id"]]
        line, status = yolo_line(
            annotation["category_id"],
            annotation["bbox"],
            image["width"],
            image["height"],
        )
        stats[status] += 1
        if line:
            labels_by_image_id[annotation["image_id"]].append(line)
            stats[f"class_{line.split()[0]}"] += 1

    for image in data["images"]:
        label_file = label_target / f"{Path(image['file_name']).stem}.txt"
        lines = labels_by_image_id.get(image["id"], [])
        label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return stats


def write_yaml():
    names = "\n".join(f"  {class_id}: {name}" for _, (class_id, name) in CLASS_MAP.items())
    yaml_text = f"""path: {TARGET.as_posix()}
train: images/train
val: images/val

names:
{names}
"""
    (TARGET / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main():
    all_stats = {}
    for source_split, target_split in SPLITS.items():
        all_stats[target_split] = convert_split(source_split, target_split)
    write_yaml()

    print(f"Created YOLO dataset at: {TARGET}")
    for split, stats in all_stats.items():
        print(f"\n{split}:")
        for key in sorted(stats):
            print(f"  {key}: {stats[key]}")


if __name__ == "__main__":
    main()
