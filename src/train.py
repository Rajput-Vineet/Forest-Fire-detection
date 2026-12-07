"""Step 5: train the network.

Run:  python src/train.py            (options: --epochs 60 --batch-size 16)

After every epoch the model is checked on the validation set. The weights with the
best validation score are saved to outputs/best_model.pt.
"""
import argparse
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, CHECKPOINT, CLASSES, EPOCHS, LEARNING_RATE, OUTPUT_DIR,
                    SEED, WEIGHT_DECAY)
from dataset import FireDataset, collate
from loss import FireLoss
from model import FireNet
from utils import average_precision, decode


@torch.no_grad()
def run_model(model, loader, device, criterion=None):
    """Run the model over a whole dataset without training.
    Returns the true labels, predicted labels, predicted boxes, true boxes, mean loss."""
    model.eval()
    labels, predictions, detections, truths, losses = [], [], [], [], []
    for images, batch_labels, targets, boxes in loader:
        images = images.to(device)
        class_scores, grid = model(images)
        if criterion is not None:
            loss, _ = criterion(class_scores, grid, batch_labels.to(device), targets.to(device))
            losses.append(loss.item())
        labels.extend(batch_labels.tolist())
        predictions.extend(class_scores.argmax(dim=1).tolist())
        detections.extend(decode(grid, conf_threshold=0.05))
        truths.extend(boxes)
    mean_loss = float(np.mean(losses)) if losses else None
    return np.array(labels), np.array(predictions), detections, truths, mean_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_set = FireDataset("train", augment=True)
    val_set = FireDataset("val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate)
    print(f"train images: {len(train_set)}   val images: {len(val_set)}")

    # Class weight = total / (number of classes * images in that class).
    counts = np.bincount(train_set.labels, minlength=len(CLASSES))
    class_weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    print("class weights:", {c: round(w, 2) for c, w in zip(CLASSES, class_weights.tolist())})

    model = FireNet().to(device)
    criterion = FireLoss(class_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # Learning rate rises for the first 10% of training, then falls smoothly to ~0.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=args.epochs * len(train_loader), pct_start=0.1)

    history, best_score = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        sums = {"total": 0.0, "class": 0.0, "object": 0.0, "box": 0.0}
        for images, labels, targets, _ in train_loader:
            images, labels, targets = images.to(device), labels.to(device), targets.to(device)
            class_scores, grid = model(images)                      # forward pass
            loss, parts = criterion(class_scores, grid, labels, targets)
            optimizer.zero_grad()
            loss.backward()                                         # compute gradients
            optimizer.step()                                        # update the weights
            scheduler.step()
            sums["total"] += loss.item()
            for name in parts:
                sums[name] += parts[name]
        train = {name: value / len(train_loader) for name, value in sums.items()}

        labels, predictions, detections, truths, val_loss = run_model(model, val_loader, device, criterion)
        accuracy = float((labels == predictions).mean())
        ap, _, _, _ = average_precision(detections, truths)
        score = (accuracy + ap) / 2  # one number that rewards both tasks equally

        history.append({"epoch": epoch, "train_loss": train["total"], "train_class": train["class"],
                        "train_object": train["object"], "train_box": train["box"],
                        "val_loss": val_loss, "val_accuracy": accuracy, "val_ap50": ap})
        flag = ""
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_accuracy": accuracy, "val_ap50": ap}, CHECKPOINT)
            flag = "  <- saved"
        print(f"epoch {epoch:3d}/{args.epochs}  train {train['total']:.3f} "
              f"(class {train['class']:.3f} object {train['object']:.3f} box {train['box']:.3f})  "
              f"val {val_loss:.3f}  acc {accuracy:.3f}  AP50 {ap:.3f}  {time.time() - start:.0f}s{flag}")

    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=1))
    epochs = [h["epoch"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="classification accuracy")
    axes[1].plot(epochs, [h["val_ap50"] for h in history], label="detection AP@0.5")
    axes[1].set(title="Validation metrics", xlabel="epoch", ylim=(0, 1.02)); axes[1].legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "training_curves.png", dpi=130)
    print("best validation score:", round(best_score, 4), "| saved", CHECKPOINT)


if __name__ == "__main__":
    main()
