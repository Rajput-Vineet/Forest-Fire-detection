"""Step 6: measure the trained model on the test set (images it has never seen).

Run:  python src/evaluate.py      (options: --weights outputs/finetuned.pt --output-dir somewhere)

Results are reported separately for the two datasets, because they test different
things: D-Fire is varied (many cameras and places), UAVs-FFDB is one site from a drone.

Writes to outputs/: metrics.json, confusion_matrix.png, test_predictions.png
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, CACHE_DIR, CHECKPOINT, FIRE, OBJECTS, OUTPUT_DIR, SEED, SMOKE,
                    WORKERS)
from dataset import FireDataset, collate
from model import FireNet
from train import run_model
from utils import average_precision, only_class, precision_recall_at

CATEGORIES = ["no fire or smoke", "smoke only", "fire only", "fire and smoke"]


def yes_no_scores(truth, predicted):
    """Accuracy, precision and recall for one yes/no question."""
    true_positive = int((truth & predicted).sum())
    return {"accuracy": float((truth == predicted).mean()),
            "precision": true_positive / max(int(predicted.sum()), 1),
            "recall": true_positive / max(int(truth.sum()), 1),
            "missed": int((truth & ~predicted).sum()),
            "false_alarms": int((~truth & predicted).sum()),
            "images": int(len(truth))}


def box_scores(result, keep, class_id, threshold=None):
    """AP@0.5 for one object type on the selected images, plus precision and recall
    at the given confidence threshold."""
    detections, truths = only_class(result["detections"], result["truths"], class_id)
    detections = [d for d, k in zip(detections, keep) if k]
    truths = [t for t, k in zip(truths, keep) if k]
    ap, precision, recall, scores = average_precision(detections, truths)
    if threshold is None:  # choose the threshold with the best F1 (used on validation only)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        threshold = float(scores[f1.argmax()])
    box_precision, box_recall = precision_recall_at(detections, truths, threshold)
    return {"ap50": ap, "threshold": threshold, "precision": box_precision, "recall": box_recall,
            "boxes": int(sum(len(t) for t in truths))}


def draw_boxes(axis, boxes, colour, style="-"):
    for x1, y1, x2, y2 in boxes:
        axis.add_patch(plt.Rectangle((x1 * 384, y1 * 288), (x2 - x1) * 384, (y2 - y1) * 288,
                                     fill=False, edgecolor=colour, linewidth=1.6, linestyle=style))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(CHECKPOINT),
                        help="model file to test (default outputs/best_model.pt)")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR),
                        help="where to write the results (default outputs/); use another "
                             "folder to test a candidate model without replacing the saved results")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    model = FireNet().to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"loaded {args.weights} (epoch {checkpoint['epoch']})")

    def evaluate(split):
        dataset = FireDataset(split)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate, num_workers=args.workers)
        return dataset, run_model(model, loader, device)

    # Pick the box-confidence thresholds on the VALIDATION set (best F1), then use them
    # unchanged on the test set. Tuning them on the test set would be cheating.
    _, val = evaluate("val")
    thresholds = [box_scores(val, val["known"][:, class_id], class_id)["threshold"]
                  for class_id in range(len(OBJECTS))]
    print("box thresholds chosen on validation:", {name: round(t, 2) for name, t in zip(OBJECTS, thresholds)})

    test_set, test = evaluate("test")
    source = np.array([r["source"] for r in test_set.records])
    truth = test["labels"] > 0.5
    predicted = test["probabilities"] > 0.5
    metrics = {"checkpoint_epoch": checkpoint["epoch"],
               "thresholds": {name: thresholds[i] for i, name in enumerate(OBJECTS)}}

    # ---------------- D-Fire: varied images, smoke and fire
    dfire = source == "dfire"
    true_category = truth[dfire, SMOKE] * 1 + truth[dfire, FIRE] * 2      # 0 none, 1 smoke, 2 fire, 3 both
    predicted_category = predicted[dfire, SMOKE] * 1 + predicted[dfire, FIRE] * 2
    matrix = np.zeros((4, 4), dtype=int)
    np.add.at(matrix, (true_category, predicted_category), 1)
    metrics["dfire"] = {
        "images": int(dfire.sum()),
        "category_accuracy": float((true_category == predicted_category).mean()),
        "fire": yes_no_scores(truth[dfire, FIRE], predicted[dfire, FIRE]),
        "smoke": yes_no_scores(truth[dfire, SMOKE], predicted[dfire, SMOKE]),
        "fire_boxes": box_scores(test, dfire, FIRE, thresholds[FIRE]),
        "smoke_boxes": box_scores(test, dfire, SMOKE, thresholds[SMOKE]),
        "confusion_matrix": matrix.tolist(),
    }
    # ---------------- UAVs-FFDB: one site from a drone, fire only
    uav = source == "uav"
    metrics["uav"] = {
        "images": int(uav.sum()),
        "fire": yes_no_scores(truth[uav, FIRE], predicted[uav, FIRE]),
        "fire_boxes": box_scores(test, uav, FIRE, thresholds[FIRE]),
        # Smoke is only known for the no-fire drone images (there is none), so the
        # one thing we can count is how often smoke is wrongly reported on them.
        "no_fire_images": int((uav & ~truth[:, FIRE]).sum()),
        "smoke_false_alarms": int((uav & ~truth[:, FIRE] & predicted[:, SMOKE]).sum()),
    }
    # ---------------- aerial "no fire" frames (optional third set): every alarm is false
    aerial = source == "aerial_negative"
    if aerial.any():
        metrics["aerial_negatives"] = {
            "images": int(aerial.sum()),
            "fire_false_alarms": int((aerial & predicted[:, FIRE]).sum()),
            "smoke_false_alarms": int((aerial & predicted[:, SMOKE]).sum()),
            "any_false_alarm": int((aerial & predicted.any(axis=1)).sum()),
        }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))

    for name, key in (("D-Fire", "dfire"), ("UAVs-FFDB", "uav")):
        m = metrics[key]
        print(f"\n===== {name} test set: {m['images']} images =====")
        if key == "dfire":
            print(f"4-category accuracy: {m['category_accuracy']:.4f}")
        for question in ("fire", "smoke"):
            if question in m:
                q = m[question]
                print(f"{question + ' yes/no:':<15} accuracy {q['accuracy']:.4f}  precision {q['precision']:.4f}  "
                      f"recall {q['recall']:.4f}  (missed {q['missed']}, false alarms {q['false_alarms']})")
        for boxes in ("fire_boxes", "smoke_boxes"):
            if boxes in m:
                b = m[boxes]
                print(f"{boxes + ':':<15} AP@0.5 {b['ap50']:.4f}  at confidence >= {b['threshold']:.2f}: "
                      f"precision {b['precision']:.3f}  recall {b['recall']:.3f}  ({b['boxes']} true boxes)")
        if key == "uav":
            print(f"smoke wrongly reported on {m['smoke_false_alarms']} of {m['no_fire_images']} no-fire images")
    if "aerial_negatives" in metrics:
        m = metrics["aerial_negatives"]
        print(f"\n===== aerial 'no fire' test frames: {m['images']} images =====")
        print(f"false alarms: fire {m['fire_false_alarms']}, smoke {m['smoke_false_alarms']}, "
              f"either {m['any_false_alarm']} ({m['any_false_alarm'] / m['images']:.1%})")

    # ---------------- confusion matrix picture (D-Fire)
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(4), yticks=range(4), xlabel="predicted", ylabel="true",
             title="Confusion matrix (D-Fire test set)")
    axis.set_xticklabels(CATEGORIES, rotation=30, ha="right"); axis.set_yticklabels(CATEGORIES)
    for i in range(4):
        for j in range(4):
            axis.text(j, i, matrix[i, j], ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    figure.tight_layout(); figure.savefig(out_dir / "confusion_matrix.png", dpi=130)

    # ---------------- example predictions
    rng = random.Random(SEED)
    chosen = rng.sample(list(np.where(dfire)[0]), 9) + rng.sample(list(np.where(uav)[0]), 3)
    figure, axes = plt.subplots(3, 4, figsize=(16, 9.8))
    for axis, index in zip(axes.flat, chosen):
        axis.imshow(Image.open(CACHE_DIR / test_set.records[index]["path"])); axis.axis("off")
        draw_boxes(axis, test["truths"][index][:, 1:], "lime", style="--")
        detections = test["detections"][index]
        for class_id, colour in ((SMOKE, "deepskyblue"), (FIRE, "red")):
            kept = detections[(detections[:, 5] == class_id) & (detections[:, 4] >= thresholds[class_id])]
            draw_boxes(axis, kept[:, :4], colour)
        category = int(truth[index, SMOKE]) + 2 * int(truth[index, FIRE])
        guess = int(predicted[index, SMOKE]) + 2 * int(predicted[index, FIRE])
        if source[index] == "uav":  # smoke is not labelled there, so compare fire only
            category, guess = 2 * int(truth[index, FIRE]), 2 * int(predicted[index, FIRE])
        axis.set_title(f"true: {CATEGORIES[category]}\npred: {CATEGORIES[guess]}", fontsize=9,
                       color="black" if category == guess else "red")
    figure.suptitle("Dashed green = true box, red = predicted fire, blue = predicted smoke", fontsize=11)
    figure.tight_layout(); figure.savefig(out_dir / "test_predictions.png", dpi=110)
    print("\nsaved metrics.json, confusion_matrix.png, test_predictions.png in", out_dir)


if __name__ == "__main__":
    main()
