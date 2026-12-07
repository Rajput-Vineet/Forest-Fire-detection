"""Step 6: measure the trained model on the test set (images it has never seen).

Run:  python src/evaluate.py

Writes to outputs/: metrics.json, confusion_matrix.png, test_predictions.png
"""
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CHECKPOINT, CLASSES, FIRE_CLASS_IDS, OUTPUT_DIR, SEED
from dataset import FireDataset, collate
from model import FireNet
from train import run_model
from utils import average_precision, precision_recall_at


def draw_boxes(axis, boxes, colour, width, height):
    for x1, y1, x2, y2 in boxes:
        axis.add_patch(plt.Rectangle((x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height,
                                     fill=False, edgecolor=colour, linewidth=1.5))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = FireNet().to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"loaded weights from epoch {checkpoint['epoch']}")

    # Pick the box-confidence threshold on the VALIDATION set (best F1), then use it
    # unchanged on the test set. Tuning it on the test set would be cheating.
    val_loader = DataLoader(FireDataset("val"), batch_size=BATCH_SIZE, collate_fn=collate)
    _, _, val_detections, val_truths, _ = run_model(model, val_loader, device)
    _, precision, recall, scores = average_precision(val_detections, val_truths)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    threshold = float(scores[f1.argmax()])

    test_set = FireDataset("test")
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, collate_fn=collate)
    labels, predictions, detections, truths, _ = run_model(model, test_loader, device)

    # ---------------- classification
    accuracy = float((labels == predictions).mean())
    is_fire = np.isin(labels, list(FIRE_CLASS_IDS))
    said_fire = np.isin(predictions, list(FIRE_CLASS_IDS))
    fire_accuracy = float((is_fire == said_fire).mean())
    missed_fires = int((is_fire & ~said_fire).sum())
    false_alarms = int((~is_fire & said_fire).sum())
    print(f"\n4-class accuracy:        {accuracy:.4f}")
    print(f"fire / no-fire accuracy: {fire_accuracy:.4f}  "
          f"(missed fires: {missed_fires}, false alarms: {false_alarms})\n")
    print(classification_report(labels, predictions, target_names=CLASSES, digits=3, zero_division=0))
    matrix = confusion_matrix(labels, predictions, labels=range(len(CLASSES)))

    # ---------------- detection
    ap, _, _, _ = average_precision(detections, truths)
    box_precision, box_recall = precision_recall_at(detections, truths, threshold)
    print(f"detection AP@0.5: {ap:.4f}")
    print(f"at confidence >= {threshold:.2f}: precision {box_precision:.3f}  recall {box_recall:.3f}")

    report = classification_report(labels, predictions, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps({
        "test_images": len(test_set), "accuracy": accuracy, "fire_vs_no_fire_accuracy": fire_accuracy,
        "missed_fires": missed_fires, "false_alarms": false_alarms,
        "per_class": {c: report[c] for c in CLASSES}, "confusion_matrix": matrix.tolist(),
        "detection_ap50": ap, "conf_threshold": threshold,
        "box_precision": box_precision, "box_recall": box_recall,
        "checkpoint_epoch": checkpoint["epoch"]}, indent=1))

    # ---------------- confusion matrix picture
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xlabel="predicted",
             ylabel="true", title="Confusion matrix (test set)")
    axis.set_xticklabels(CLASSES, rotation=30, ha="right"); axis.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            axis.text(j, i, matrix[i, j], ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    figure.tight_layout(); figure.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=130)

    # ---------------- example predictions: green = true box, red = predicted box
    chosen = random.Random(SEED).sample(range(len(test_set)), 12)
    figure, axes = plt.subplots(3, 4, figsize=(16, 9.5))
    for axis, index in zip(axes.flat, chosen):
        image = test_set.images[index]
        height, width = image.shape[:2]
        axis.imshow(image); axis.axis("off")
        draw_boxes(axis, truths[index], "lime", width, height)
        kept = detections[index][detections[index][:, 4] >= threshold]
        draw_boxes(axis, kept[:, :4], "red", width, height)
        correct = labels[index] == predictions[index]
        axis.set_title(f"true: {CLASSES[labels[index]]}\npred: {CLASSES[predictions[index]]}",
                       fontsize=9, color="black" if correct else "red")
    figure.tight_layout(); figure.savefig(OUTPUT_DIR / "test_predictions.png", dpi=110)
    print("saved metrics.json, confusion_matrix.png, test_predictions.png in", OUTPUT_DIR)


if __name__ == "__main__":
    main()
