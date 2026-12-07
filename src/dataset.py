"""Step 2: turn the records in splits.json into tensors the network can train on.

Each item is
  image   3 x 288 x 384 float tensor, pixel values 0..1
  label   class id 0..3                              (for the classification head)
  target  5 x 18 x 24 grid: objectness, x, y, w, h   (for the detection head)
  boxes   the true boxes as [x1, y1, x2, y2] in 0..1 (used only for evaluation)
"""
import json
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import GRID_H, GRID_W, IMG_H, IMG_W, ROOT, SPLIT_FILE


def encode_boxes(boxes):
    """Write the true boxes into the 18 x 24 grid the detection head predicts.

    The cell that contains a box's centre is made responsible for that box:
      channel 0  objectness = 1
      channel 1  x offset of the centre inside the cell (0..1)
      channel 2  y offset of the centre inside the cell (0..1)
      channel 3  box width  as a fraction of the image width
      channel 4  box height as a fraction of the image height
    Every other cell stays all zeros ("no fire here").
    """
    target = np.zeros((5, GRID_H, GRID_W), dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        gx = (x1 + x2) / 2 * GRID_W
        gy = (y1 + y2) / 2 * GRID_H
        col = min(int(gx), GRID_W - 1)
        row = min(int(gy), GRID_H - 1)
        target[:, row, col] = [1.0, gx - col, gy - row, x2 - x1, y2 - y1]
    return target


def augment(image, boxes):
    """Random changes applied to TRAINING images only, so the network sees a slightly
    different version each epoch and cannot simply memorise the pictures."""
    # 1. Horizontal flip: mirror the image and mirror the box x-coordinates.
    if random.random() < 0.5:
        image = image[:, ::-1]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]

    # 2. Zoom: cut out a random window covering 70-100% of the image and stretch it
    #    back to full size. Boxes are moved into the window's coordinates.
    if random.random() < 0.5:
        scale = random.uniform(0.7, 1.0)
        left = random.uniform(0, 1 - scale)
        top = random.uniform(0, 1 - scale)
        new = boxes.copy()
        new[:, [0, 2]] = (new[:, [0, 2]] - left) / scale
        new[:, [1, 3]] = (new[:, [1, 3]] - top) / scale
        clipped = np.clip(new, 0.0, 1.0)
        area_before = (new[:, 2] - new[:, 0]) * (new[:, 3] - new[:, 1])
        area_after = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = area_after >= 0.3 * area_before  # drop boxes mostly cut off
        # Only use the zoom if it does not remove every fire from a fire image.
        if len(boxes) == 0 or keep.any():
            x0, y0 = int(left * IMG_W), int(top * IMG_H)
            x1, y1 = int((left + scale) * IMG_W), int((top + scale) * IMG_H)
            crop = Image.fromarray(np.ascontiguousarray(image[y0:y1, x0:x1]))
            image = np.asarray(crop.resize((IMG_W, IMG_H), Image.BILINEAR))
            boxes = clipped[keep]

    # 3. Mild brightness / contrast change. Kept small on purpose: brightness is
    #    what separates the "evening" classes from the "pre-evening" ones.
    brightness = random.uniform(0.85, 1.15)
    contrast = random.uniform(0.85, 1.15)
    pixels = image.astype(np.float32)
    mean = pixels.mean()
    pixels = (pixels - mean) * contrast + mean * brightness
    image = np.clip(pixels, 0, 255).astype(np.uint8)
    return image, boxes


class FireDataset(Dataset):
    def __init__(self, split, augment=False):
        records = json.loads(SPLIT_FILE.read_text())[split]
        self.augment = augment
        self.paths = [r["path"] for r in records]
        self.labels = [r["label"] for r in records]
        self.boxes = [np.array(r["boxes"], dtype=np.float32).reshape(-1, 4) for r in records]
        # Load and resize every image once and keep it in memory (about 330 KB each),
        # so training does not re-read PNG files from disk every epoch.
        self.images = []
        for path in self.paths:
            with Image.open(ROOT / path) as im:
                im = im.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
                self.images.append(np.asarray(im))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, boxes = self.images[index], self.boxes[index]
        if self.augment:
            image, boxes = augment(image, boxes)
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        target = torch.from_numpy(encode_boxes(boxes))
        return tensor, self.labels[index], target, boxes


def collate(batch):
    """Stack a list of items into one batch. Boxes stay a list because each image
    has a different number of them."""
    images, labels, targets, boxes = zip(*batch)
    return torch.stack(images), torch.tensor(labels), torch.stack(targets), list(boxes)
