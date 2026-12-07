"""Helpers for the detection side: turning the grid into boxes, and scoring them."""
import numpy as np
import torch

from config import GRID_H, GRID_W, MATCH_IOU, NMS_IOU, OBJECTS


def iou(box, boxes):
    """Intersection over Union between one box and an array of boxes.
    0 = no overlap, 1 = identical. All boxes are [x1, y1, x2, y2]."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return intersection / (area + areas - intersection + 1e-9)


def non_max_suppression(detections, iou_threshold=NMS_IOU):
    """Neighbouring cells often report the same object. Keep the most confident box
    and delete the others that overlap it; repeat with what is left."""
    detections = detections[np.argsort(-detections[:, 4])]
    kept = []
    while len(detections):
        best = detections[0]
        kept.append(best)
        detections = detections[1:]
        if len(detections):
            detections = detections[iou(best[:4], detections[:, :4]) < iou_threshold]
    return np.array(kept).reshape(-1, 6)


def decode(grid, conf_threshold, max_boxes=30):
    """Convert the raw 10 x 18 x 24 output into boxes for each image in the batch.
    conf_threshold is one number, or one per object type [smoke, fire].
    Returns a list of arrays with rows [x1, y1, x2, y2, score, class], coordinates 0..1."""
    thresholds = np.broadcast_to(np.asarray(conf_threshold, dtype=np.float32), (len(OBJECTS),))
    grid = torch.sigmoid(grid.float()).cpu().numpy()
    grid = grid.reshape(len(grid), len(OBJECTS), 5, GRID_H, GRID_W)
    results = []
    for image_grid in grid:
        found = []
        for class_id, g in enumerate(image_grid):
            rows, cols = np.where(g[0] > thresholds[class_id])
            centre_x = (cols + g[1, rows, cols]) / GRID_W
            centre_y = (rows + g[2, rows, cols]) / GRID_H
            w, h = g[3, rows, cols], g[4, rows, cols]
            boxes = np.stack([centre_x - w / 2, centre_y - h / 2,
                              centre_x + w / 2, centre_y + h / 2], axis=1)
            detections = np.concatenate([np.clip(boxes, 0, 1), g[0, rows, cols][:, None],
                                         np.full((len(rows), 1), class_id)], axis=1)
            found.append(non_max_suppression(detections)[:max_boxes])  # per object type
        results.append(np.concatenate(found))
    return results


def only_class(detections, truths, class_id):
    """Keep just one object type: detections become rows [x1, y1, x2, y2, score] and
    truths rows [x1, y1, x2, y2]."""
    return ([d[d[:, 5] == class_id][:, :5] for d in detections],
            [t[t[:, 0] == class_id][:, 1:] for t in truths])


def average_precision(detections, truths, iou_threshold=MATCH_IOU):
    """Standard detection metric (AP@0.5) for one object type.

    Go through every predicted box from most to least confident. A prediction is a
    true positive if it overlaps a not-yet-matched true box with IoU >= 0.5,
    otherwise a false positive. That gives a precision/recall curve; AP is the
    area under it (1.0 = perfect).

    Returns ap, precision[], recall[], scores[] (the last three share an index).
    """
    total_truths = sum(len(t) for t in truths)
    entries = sorted(((d[4], i, d[:4]) for i, dets in enumerate(detections) for d in dets),
                     key=lambda e: -e[0])
    matched = [np.zeros(len(t), dtype=bool) for t in truths]
    hits = np.zeros(len(entries))
    for k, (_, image_index, box) in enumerate(entries):
        true_boxes = truths[image_index]
        if len(true_boxes) == 0:
            continue
        overlaps = iou(box, true_boxes)
        best = overlaps.argmax()
        if overlaps[best] >= iou_threshold and not matched[image_index][best]:
            matched[image_index][best] = True
            hits[k] = 1
    true_positives = np.cumsum(hits)
    precision = true_positives / (np.arange(len(entries)) + 1)
    recall = true_positives / max(total_truths, 1)
    scores = np.array([e[0] for e in entries])

    # Area under the precision/recall curve.
    p = np.concatenate([[0.0], precision, [0.0]])
    r = np.concatenate([[0.0], recall, [1.0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    ap = float(np.sum((r[1:] - r[:-1]) * p[1:]))
    return ap, precision, recall, scores


def precision_recall_at(detections, truths, conf_threshold):
    """Precision and recall when only boxes scoring >= conf_threshold are kept."""
    kept = [d[d[:, 4] >= conf_threshold] for d in detections]
    _, precision, recall, _ = average_precision(kept, truths)
    if len(precision) == 0:
        return 0.0, 0.0
    return float(precision[-1]), float(recall[-1])
