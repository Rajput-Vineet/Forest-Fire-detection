"""Step 1: read the datasets, resize every image once, and write dataset/splits.json.

The datasets combined:
  D-Fire     ~21,500 varied images with smoke and fire boxes (YOLO text labels).
             It already comes divided into train / val / test.
  UAVs-FFDB  ~1,600 drone images of one site with fire boxes (Pascal VOC XML).
             We split it ourselves, in blocks of consecutive frames.
  Aerial negatives (optional): frames from aerial videos with no fire and no smoke,
             made by collect_negatives.py. Each video goes wholly into one split.

For every image we record
  - where its resized copy is stored
  - its boxes as [class, x1, y1, x2, y2] with class 0 = smoke, 1 = fire and all
    coordinates divided by the image size, so they are between 0 and 1
  - whether the smoke answer is known for it (UAVs-FFDB has no smoke labels, so for
    its fire images the model is never told "there is no smoke here")

Run:  python src/prepare_data.py
"""
import csv
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from multiprocessing import Pool

from PIL import Image

from config import (BLOCK_SIZE, CACHE_DIR, DFIRE_DIR, FIRE, IMG_H, IMG_W, NEGATIVES_DIR,
                    NEGATIVES_MANIFEST, OBJECTS, SEED, SMOKE, SPLIT_FILE, TRAIN_FRACTION,
                    UAV_ANNOTATIONS, UAV_FIRE_FOLDERS, UAV_IMAGES, VAL_FRACTION)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_yolo_boxes(label_file):
    """D-Fire label line: 'class centre_x centre_y width height', all already 0..1."""
    boxes = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
            x1, y1 = max(cx - w / 2, 0.0), max(cy - h / 2, 0.0)
            x2, y2 = min(cx + w / 2, 1.0), min(cy + h / 2, 1.0)
            if class_id in (SMOKE, FIRE) and x2 - x1 > 0.002 and y2 - y1 > 0.002:
                boxes.append([class_id, x1, y1, x2, y2])
    return boxes


def read_voc_boxes(xml_file):
    """UAVs-FFDB label: pixel corners in an XML file. Every box is a fire."""
    root = ET.parse(xml_file).getroot()
    width = float(root.find("size/width").text)
    height = float(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        if x2 > x1 and y2 > y1:
            boxes.append([FIRE, x1 / width, y1 / height, x2 / width, y2 / height])
    return boxes


def frame_number(path):
    """efi_123.png -> 123"""
    return int(re.search(r"(\d+)$", path.stem).group(1))


def collect_dfire():
    """Returns a list of (split, source image path, record)."""
    base = next(p.parent for p in DFIRE_DIR.rglob("train") if (p / "images").is_dir())
    items = []
    for split in ("train", "val", "test"):
        for image in sorted((base / split / "images").iterdir()):
            if image.suffix.lower() not in IMAGE_TYPES:
                continue
            boxes = read_yolo_boxes(base / split / "labels" / f"{image.stem}.txt")
            record = {"path": f"{split}/dfire_{image.stem}.jpg", "source": "dfire",
                      "boxes": boxes, "smoke_labelled": True}
            items.append((split, image, record))
    return items


def collect_uav():
    xml_by_name = {p.stem: p for p in UAV_ANNOTATIONS.rglob("*.xml")}
    rng = random.Random(SEED)
    items = []
    for folder in sorted(p for p in UAV_IMAGES.iterdir() if p.is_dir()):
        images = sorted(folder.rglob("*.png"), key=frame_number)
        # Neighbouring frames show the same scene, so whole blocks of 10 frames go to
        # one split. Otherwise near-identical frames would sit in both train and test.
        blocks = defaultdict(list)
        for image in images:
            blocks[(frame_number(image) - 1) // BLOCK_SIZE].append(image)
        block_ids = sorted(blocks)
        rng.shuffle(block_ids)
        n_train = round(len(block_ids) * TRAIN_FRACTION)
        n_val = round(len(block_ids) * VAL_FRACTION)
        for i, block_id in enumerate(block_ids):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for image in blocks[block_id]:
                boxes = read_voc_boxes(xml_by_name[image.stem]) if image.stem in xml_by_name else []
                assert bool(boxes) == (folder.name in UAV_FIRE_FOLDERS), image
                # Smoke was never annotated in this dataset. In a fire image we therefore
                # do not know whether smoke is visible; a plain forest image with no
                # fire certainly has none, so there the answer "no smoke" is known.
                record = {"path": f"{split}/uav_{image.stem}.jpg", "source": "uav",
                          "boxes": boxes, "smoke_labelled": not boxes}
                items.append((split, image, record))
    return items


def collect_negatives():
    """Aerial frames with no fire and no smoke, from collect_negatives.py. clips.csv says
    which split each video belongs to; its frames are in frames/<clip>/. Nothing is
    returned if that dataset has not been made."""
    if not NEGATIVES_MANIFEST.exists():
        return []
    items = []
    with NEGATIVES_MANIFEST.open(newline="", encoding="utf-8-sig") as file:  # -sig: skip a byte-order mark
        for clip in csv.DictReader(file):
            for image in sorted((NEGATIVES_DIR / "frames" / clip["clip"]).glob("*.jpg")):
                # Neither fire nor smoke is in these frames, so both answers are known: no.
                record = {"path": f"{clip['split']}/neg_{image.stem}.jpg", "source": "aerial_negative",
                          "boxes": [], "smoke_labelled": True}
                items.append((clip["split"], image, record))
    return items


def resize_and_save(job):
    """Resize one image to 384x288 and store it as a JPEG. Returns False if unreadable."""
    source, destination = job
    try:
        if not destination.exists():
            with Image.open(source) as image:
                image.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR).save(destination, quality=92)
        return True
    except Exception:
        return False


def main():
    items = collect_dfire() + collect_uav() + collect_negatives()
    for split in ("train", "val", "test"):
        (CACHE_DIR / split).mkdir(parents=True, exist_ok=True)
    jobs = [(image, CACHE_DIR / record["path"]) for _, image, record in items]
    print(f"resizing {len(jobs)} images into {CACHE_DIR} ...")
    with Pool(6) as pool:
        readable = pool.map(resize_and_save, jobs, chunksize=64)
    print("unreadable images skipped:", readable.count(False))

    splits = {"train": [], "val": [], "test": []}
    for (split, _, record), ok in zip(items, readable):
        if ok:
            splits[split].append(record)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)  # dataset/ is absent when the data lives elsewhere
    SPLIT_FILE.write_text(json.dumps(splits))

    def has(record, class_id):
        return any(box[0] == class_id for box in record["boxes"])

    print(f"\n{'':<26}{'train':>8}{'val':>8}{'test':>8}")
    rows = [
        ("D-Fire images", lambda r: r["source"] == "dfire"),
        ("  no fire, no smoke", lambda r: r["source"] == "dfire" and not r["boxes"]),
        ("  smoke only", lambda r: r["source"] == "dfire" and has(r, SMOKE) and not has(r, FIRE)),
        ("  fire only", lambda r: r["source"] == "dfire" and has(r, FIRE) and not has(r, SMOKE)),
        ("  fire and smoke", lambda r: r["source"] == "dfire" and has(r, FIRE) and has(r, SMOKE)),
        ("UAV images", lambda r: r["source"] == "uav"),
        ("  with fire", lambda r: r["source"] == "uav" and has(r, FIRE)),
        ("  without fire", lambda r: r["source"] == "uav" and not has(r, FIRE)),
        ("aerial negatives", lambda r: r["source"] == "aerial_negative"),
        ("all images", lambda r: True),
    ]
    for name, test in rows:
        print(f"{name:<26}" + "".join(f"{sum(test(r) for r in splits[s]):>8}" for s in splits))
    for class_id, name in enumerate(OBJECTS):
        counts = [sum(box[0] == class_id for r in splits[s] for box in r["boxes"]) for s in splits]
        print(f"{name + ' boxes':<26}" + "".join(f"{c:>8}" for c in counts))
    print("saved", SPLIT_FILE)


if __name__ == "__main__":
    main()
