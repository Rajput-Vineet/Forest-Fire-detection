"""Step 2: turn the records in splits.json into tensors the network can train on.

Each item is
  image    3 x 288 x 384 float tensor, pixel values 0..1
  labels   [has_smoke, has_fire] as 0/1                     (classification head)
  known    [1 or 0, 1]: whether the smoke answer is known for this image
  target   10 x 18 x 24 grid: (objectness, x, y, w, h) for smoke, then for fire
                                                             (detection head)
  boxes    the true boxes as [class, x1, y1, x2, y2] in 0..1 (evaluation only)
"""
import json
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import CACHE_DIR, FIRE, GRID_H, GRID_W, IMG_H, IMG_W, OBJECTS, SMOKE, SPLIT_FILE


def encode_boxes(boxes):
    """Write the true boxes into the grid the detection head predicts.

    There is one 18 x 24 grid per object type (smoke, fire), each with 5 channels.
    The cell that contains a box's centre is made responsible for that box:
      objectness = 1
      x, y       = position of the centre inside the cell (0..1)
      w, h       = box width and height as a fraction of the whole image
    Every other cell stays all zeros ("nothing centred here").
    Keeping smoke and fire in separate grids lets a fire sit inside a smoke cloud
    without the two competing for the same cell.
    """
    target = np.zeros((len(OBJECTS), 5, GRID_H, GRID_W), dtype=np.float32)
    for class_id, x1, y1, x2, y2 in boxes:
        gx = (x1 + x2) / 2 * GRID_W
        gy = (y1 + y2) / 2 * GRID_H
        col = min(int(gx), GRID_W - 1)
        row = min(int(gy), GRID_H - 1)
        target[int(class_id), :, row, col] = [1.0, gx - col, gy - row, x2 - x1, y2 - y1]
    return target.reshape(-1, GRID_H, GRID_W)


def augment(image, boxes):
    """Random changes applied to TRAINING images only, so the network sees a slightly
    different version each epoch and cannot simply memorise the pictures."""
    # 1. Horizontal flip: mirror the image and mirror the box x-coordinates.
    if random.random() < 0.5:
        image = image[:, ::-1]
        boxes = boxes.copy()
        boxes[:, [1, 3]] = 1.0 - boxes[:, [3, 1]]

    # 2. Zoom: cut out a random window covering 60-100% of the image and stretch it
    #    back to full size. Boxes are moved into the window's coordinates.
    if random.random() < 0.5:
        scale = random.uniform(0.6, 1.0)
        left = random.uniform(0, 1 - scale)
        top = random.uniform(0, 1 - scale)
        moved = boxes.copy()
        moved[:, [1, 3]] = (moved[:, [1, 3]] - left) / scale
        moved[:, [2, 4]] = (moved[:, [2, 4]] - top) / scale
        clipped = moved.copy()
        clipped[:, 1:] = np.clip(moved[:, 1:], 0.0, 1.0)
        area_before = (moved[:, 3] - moved[:, 1]) * (moved[:, 4] - moved[:, 2])
        area_after = (clipped[:, 3] - clipped[:, 1]) * (clipped[:, 4] - clipped[:, 2])
        # Only use the zoom if every box stays mostly inside the window. Otherwise a
        # fire could be cut out of the picture while the label still says "fire".
        if (area_after >= 0.4 * area_before).all():
            x0, y0 = int(left * IMG_W), int(top * IMG_H)
            x1, y1 = int((left + scale) * IMG_W), int((top + scale) * IMG_H)
            crop = Image.fromarray(np.ascontiguousarray(image[y0:y1, x0:x1]))
            image = np.asarray(crop.resize((IMG_W, IMG_H), Image.BILINEAR))
            boxes = clipped

    # 3. Colour: random brightness, contrast and saturation, to imitate different
    #    cameras, weather and times of day.
    pixels = image.astype(np.float32)
    grey = pixels.mean(axis=2, keepdims=True)
    pixels = grey + (pixels - grey) * random.uniform(0.7, 1.3)          # saturation
    mean = pixels.mean()
    pixels = (pixels - mean) * random.uniform(0.75, 1.25) + mean * random.uniform(0.75, 1.25)
    return np.clip(pixels, 0, 255).astype(np.uint8), boxes


class FireDataset(Dataset):
    def __init__(self, split, augment=False):
        self.records = json.loads(SPLIT_FILE.read_text())[split]
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(CACHE_DIR / record["path"]) as file:
            image = np.array(file.convert("RGB"))
        boxes = np.array(record["boxes"], dtype=np.float32).reshape(-1, 5)
        if self.augment:
            image, boxes = augment(image, boxes)

        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        labels = torch.tensor([float((boxes[:, 0] == SMOKE).any()), float((boxes[:, 0] == FIRE).any())])
        known = torch.tensor([float(record["smoke_labelled"]), 1.0])
        target = torch.from_numpy(encode_boxes(boxes))
        return tensor, labels, known, target, boxes


def collate(batch):
    """Stack a list of items into one batch. Boxes stay a list because each image
    has a different number of them."""
    images, labels, known, targets, boxes = zip(*batch)
    return torch.stack(images), torch.stack(labels), torch.stack(known), torch.stack(targets), list(boxes)
