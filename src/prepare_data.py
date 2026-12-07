"""Step 1: read the raw dataset and write dataset/splits.json.

For every image we record
  - its path
  - its class id (0..3, taken from the folder it is in)
  - its fire boxes, read from the Pascal VOC XML file (empty for forest images)

Boxes are stored as [x1, y1, x2, y2] divided by the image width/height, so every
number is between 0 and 1 and stays valid after the image is resized.

Run:  python src/prepare_data.py
"""
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

from PIL import Image

from config import (BLOCK_SIZE, CLASSES, RAW_ANNOTATIONS, RAW_IMAGES, ROOT, SEED,
                    SPLIT_FILE, TRAIN_FRACTION, VAL_FRACTION)


def read_boxes(xml_path):
    """Return the boxes in one XML file as normalised [x1, y1, x2, y2] lists."""
    root = ET.parse(xml_path).getroot()
    width = float(root.find("size/width").text)
    height = float(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        if x2 > x1 and y2 > y1:
            boxes.append([x1 / width, y1 / height, x2 / width, y2 / height])
    return boxes, (int(width), int(height))


def frame_number(path):
    """efi_123.png -> 123"""
    return int(re.search(r"(\d+)$", path.stem).group(1))


def main():
    xml_by_name = {p.stem: p for p in RAW_ANNOTATIONS.rglob("*.xml")}
    splits = {"train": [], "val": [], "test": []}
    size_mismatches = 0
    fire_without_box = 0
    rng = random.Random(SEED)

    for class_id, class_name in enumerate(CLASSES):
        images = sorted((RAW_IMAGES / class_name).rglob("*.png"), key=frame_number)

        # Neighbouring frames show the same scene. Group them into blocks and send a
        # whole block to one split, so near-identical frames never sit in both the
        # training set and the test set (that would inflate the test score).
        blocks = defaultdict(list)
        for path in images:
            blocks[(frame_number(path) - 1) // BLOCK_SIZE].append(path)
        block_ids = sorted(blocks)
        rng.shuffle(block_ids)

        n_train = round(len(block_ids) * TRAIN_FRACTION)
        n_val = round(len(block_ids) * VAL_FRACTION)
        split_of_block = {}
        for i, block_id in enumerate(block_ids):
            split_of_block[block_id] = ("train" if i < n_train else
                                        "val" if i < n_train + n_val else "test")

        for block_id, paths in blocks.items():
            for path in paths:
                boxes = []
                if path.stem in xml_by_name:
                    boxes, xml_size = read_boxes(xml_by_name[path.stem])
                    with Image.open(path) as im:
                        if im.size != xml_size:
                            size_mismatches += 1
                    if not boxes:
                        fire_without_box += 1
                splits[split_of_block[block_id]].append({
                    "path": path.relative_to(ROOT).as_posix(),
                    "label": class_id,
                    "boxes": boxes,
                })

    SPLIT_FILE.write_text(json.dumps(splits))

    print(f"{'class':<22}{'train':>7}{'val':>7}{'test':>7}")
    for class_id, class_name in enumerate(CLASSES):
        counts = [sum(r["label"] == class_id for r in splits[s]) for s in splits]
        print(f"{class_name:<22}{counts[0]:>7}{counts[1]:>7}{counts[2]:>7}")
    totals = [len(splits[s]) for s in splits]
    print(f"{'total':<22}{totals[0]:>7}{totals[1]:>7}{totals[2]:>7}")
    boxes = [sum(len(r["boxes"]) for r in splits[s]) for s in splits]
    print(f"{'fire boxes':<22}{boxes[0]:>7}{boxes[1]:>7}{boxes[2]:>7}")
    print(f"annotation size != image size: {size_mismatches}")
    print(f"annotated images with no box:  {fire_without_box}")
    print(f"saved {SPLIT_FILE}")


if __name__ == "__main__":
    main()
