"""Step 5: train the network.

Run:  python src/train.py            (options: --epochs 30 --batch-size 32)
      python src/train.py --finetune --epochs 5   (adjust the trained model, see below)

After every epoch the model is checked on the validation set. The weights with the
best validation score are saved to outputs/best_model.pt.

--finetune starts from outputs/best_model.pt with 5x smaller learning rates and draws
--negative-share of every batch from the aerial "no fire" frames (collect_negatives.py),
which would otherwise be only ~2% of the images. It never overwrites best_model.pt: the
best epoch goes to outputs/finetuned.pt and every epoch is also kept in
<data folder>/finetune_runs/, to be compared with evaluate.py before one is adopted.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import (BATCH_SIZE, CHECKPOINT, CONF_THRESHOLD, DATA_HOME, EPOCHS, FIRE, LR_BACKBONE, LR_HEADS,
                    OBJECTS, OUTPUT_DIR, SEED, SMOKE, WEIGHT_DECAY, WORKERS)
from dataset import FireDataset, collate
from loss import FireLoss
from model import FireNet
from utils import average_precision, decode, only_class

NEGATIVE = "aerial_negative"  # the source name prepare_data.py gives the aerial "no fire" frames


@torch.no_grad()
def run_model(model, loader, device, criterion=None):
    """Run the model over a whole dataset without training.

    Returns a dictionary with, per image: the true labels [smoke, fire], the predicted
    probabilities, which labels are known, the predicted boxes and the true boxes.
    """
    model.eval()
    labels, probabilities, known, detections, truths, losses = [], [], [], [], [], []
    for images, batch_labels, batch_known, targets, boxes in loader:
        images = images.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            class_scores, grid = model(images)
        if criterion is not None:
            loss, _ = criterion(class_scores, grid, batch_labels.to(device),
                                batch_known.to(device), targets.to(device))
            losses.append(loss.item())
        labels.append(batch_labels.numpy())
        known.append(batch_known.numpy())
        probabilities.append(torch.sigmoid(class_scores.float()).cpu().numpy())
        detections.extend(decode(grid, conf_threshold=0.05))
        truths.extend(boxes)
    return {"labels": np.concatenate(labels), "probabilities": np.concatenate(probabilities),
            "known": np.concatenate(known).astype(bool), "detections": detections, "truths": truths,
            "loss": float(np.mean(losses)) if losses else None}


def summarise(result):
    """Two headline numbers: how often the yes/no answers are right, and how good the
    boxes are (AP@0.5 averaged over smoke and fire)."""
    correct = (result["probabilities"] > 0.5) == (result["labels"] > 0.5)
    accuracy = float(np.mean([correct[result["known"][:, c], c].mean() for c in (SMOKE, FIRE)]))
    smoke_known = result["known"][:, SMOKE]
    ap = {}
    for class_id, name in enumerate(OBJECTS):
        detections, truths = only_class(result["detections"], result["truths"], class_id)
        if class_id == SMOKE:  # score smoke boxes only on images that have smoke labels
            detections = [d for d, k in zip(detections, smoke_known) if k]
            truths = [t for t, k in zip(truths, smoke_known) if k]
        ap[name] = average_precision(detections, truths)[0]
    return accuracy, ap


def false_alarm_rate(result, records, thresholds):
    """Share of the aerial "no fire" images on which the model sees fire or smoke, by the
    same rule as the live detector: a probability over 0.5 or a box over its threshold."""
    rows = [i for i, r in enumerate(records) if r["source"] == NEGATIVE]
    if not rows:
        return None
    alarms = 0
    for i in rows:
        boxes = result["detections"][i]
        flagged = (result["probabilities"][i] > 0.5).any() or any(
            score >= thresholds[OBJECTS[int(class_id)]] for *_, score, class_id in boxes)
        alarms += bool(flagged)
    return alarms / len(rows)


def box_thresholds():
    """The box thresholds the live detector uses (chosen by evaluate.py)."""
    file = OUTPUT_DIR / "metrics.json"
    saved = json.loads(file.read_text()).get("thresholds") if file.exists() else None
    return saved or {name: CONF_THRESHOLD for name in OBJECTS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--resume", action="store_true",
                        help="continue from outputs/best_model.pt with 5x smaller learning rates")
    parser.add_argument("--finetune", action="store_true",
                        help="adjust outputs/best_model.pt with extra aerial 'no fire' frames; "
                             "saves to outputs/finetuned.pt, never over best_model.pt")
    parser.add_argument("--negative-share", type=float, default=0.12,
                        help="--finetune: share of each batch drawn from the aerial 'no fire' frames")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="image-loading processes; lower it if Windows runs out of memory")
    args = parser.parse_args()
    if args.finetune and args.resume:
        raise SystemExit("use --finetune or --resume, not both")

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_set, val_set = FireDataset("train", augment=True), FireDataset("val")
    sampler = None
    if args.finetune:
        # Draw the aerial "no fire" frames more often than their natural ~2% share.
        is_negative = np.array([r["source"] == NEGATIVE for r in train_set.records])
        if not is_negative.any():
            raise SystemExit("no aerial 'no fire' frames in the split: run collect_negatives.py and prepare_data.py")
        weights = np.where(is_negative, args.negative_share / is_negative.sum(),
                           (1 - args.negative_share) / (~is_negative).sum())
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(train_set),
                                        replacement=True, generator=torch.Generator().manual_seed(SEED))
        print(f"aerial 'no fire' frames: {is_negative.sum()} of {len(train_set)} "
              f"({is_negative.mean():.1%}), drawn as {args.negative_share:.0%} of each epoch")
    # On Windows each worker is a separate process with its own memory; fewer
    # workers avoids "Couldn't open shared file mapping" (error 1455) on 8-16 GB machines.
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              collate_fn=collate, drop_last=True, num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers)
    print(f"train images: {len(train_set)}   val images: {len(val_set)}")
    thresholds = box_thresholds()

    history, first_epoch, lr_scale = [], 1, 1.0
    save_to, history_file, curves_file = CHECKPOINT, OUTPUT_DIR / "history.json", OUTPUT_DIR / "training_curves.png"
    if args.finetune:
        checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        model = FireNet().to(device)
        model.load_state_dict(checkpoint["model"])
        lr_scale = 0.2
        save_to = OUTPUT_DIR / "finetuned.pt"
        history_file, curves_file = OUTPUT_DIR / "finetune_history.json", OUTPUT_DIR / "finetune_curves.png"
        runs_dir = DATA_HOME / "finetune_runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        # Score the starting model the same way, as the line to beat.
        result = run_model(model, val_loader, device, FireLoss())
        accuracy, ap = summarise(result)
        fa = false_alarm_rate(result, val_set.records, thresholds)
        history.append({"epoch": 0, "train_loss": None, "train_class": None, "train_object": None,
                        "train_box": None, "val_loss": result["loss"], "val_accuracy": accuracy,
                        "val_ap_smoke": ap["smoke"], "val_ap_fire": ap["fire"], "val_false_alarms": fa})
        print(f"starting model (epoch {checkpoint['epoch']} of the original run): acc {accuracy:.3f}  "
              f"AP smoke {ap['smoke']:.3f} fire {ap['fire']:.3f}  aerial false alarms {fa:.1%}")
    elif args.resume:
        # Continue an earlier run: start from our own saved weights and take smaller steps.
        checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        model = FireNet().to(device)
        model.load_state_dict(checkpoint["model"])
        history = json.loads((OUTPUT_DIR / "history.json").read_text())
        first_epoch, lr_scale = history[-1]["epoch"] + 1, 0.2
        print(f"resuming from the weights of epoch {checkpoint['epoch']}")
    else:
        model = FireNet(pretrained=True).to(device)   # start from the ImageNet weights
    last_epoch = first_epoch + args.epochs - 1
    criterion = FireLoss()
    # Two learning rates: small for the pretrained backbone, larger for the new heads.
    learning_rates = [LR_BACKBONE * lr_scale, LR_HEADS * lr_scale]
    optimizer = torch.optim.AdamW([
        {"params": model.backbone_parameters(), "lr": learning_rates[0]},
        {"params": model.head_parameters(), "lr": learning_rates[1]},
    ], weight_decay=WEIGHT_DECAY)
    # Learning rates rise for the first 10% of training, then fall smoothly to ~0.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rates, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    # Mixed precision: do most GPU maths in 16-bit instead of 32-bit numbers. It is
    # faster and uses less memory, which matters on a 4 GB graphics card.
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # On --resume, keep the score of the saved model; only a better one may replace it.
    best_score = checkpoint.get("score", -1.0) if args.resume else -1.0
    if args.resume and "score" not in checkpoint:  # older checkpoint: recover it from history
        old = next(h for h in history if h["epoch"] == checkpoint["epoch"])
        best_score = (old["val_accuracy"] + (old["val_ap_smoke"] + old["val_ap_fire"]) / 2) / 2
    for epoch in range(first_epoch, last_epoch + 1):
        start = time.time()
        model.train()
        sums = {"total": 0.0, "class": 0.0, "object": 0.0, "box": 0.0}
        for images, labels, known, targets, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            known, targets = known.to(device), targets.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                class_scores, grid = model(images)                  # forward pass
            loss, parts = criterion(class_scores, grid, labels, known, targets)
            optimizer.zero_grad()
            scaler.scale(loss).backward()                           # compute gradients
            scaler.step(optimizer)                                  # update the weights
            scaler.update()
            scheduler.step()
            sums["total"] += loss.item()
            for name in parts:
                sums[name] += parts[name]
        train = {name: value / len(train_loader) for name, value in sums.items()}

        result = run_model(model, val_loader, device, criterion)
        accuracy, ap = summarise(result)
        mean_ap = float(np.mean(list(ap.values())))
        score = (accuracy + mean_ap) / 2  # one number that rewards both tasks equally

        fa = false_alarm_rate(result, val_set.records, thresholds)
        history.append({"epoch": epoch, "train_loss": train["total"], "train_class": train["class"],
                        "train_object": train["object"], "train_box": train["box"],
                        "val_loss": result["loss"], "val_accuracy": accuracy,
                        "val_ap_smoke": ap["smoke"], "val_ap_fire": ap["fire"], "val_false_alarms": fa})
        flag = ""
        if args.finetune:  # keep every epoch, to choose between them after evaluating
            torch.save({"model": model.state_dict(), "epoch": epoch, "score": score},
                       runs_dir / f"finetune_epoch{epoch}.pt")
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "score": score}, save_to)
            flag = "  <- saved"
        print(f"epoch {epoch:3d}/{last_epoch}  train {train['total']:.3f} "
              f"(class {train['class']:.3f} object {train['object']:.3f} box {train['box']:.3f})  "
              f"val {result['loss']:.3f}  acc {accuracy:.3f}  AP smoke {ap['smoke']:.3f} "
              f"fire {ap['fire']:.3f}" + (f"  aerial false alarms {fa:.1%}" if fa is not None else "")
              + f"  {time.time() - start:.0f}s{flag}", flush=True)
        history_file.write_text(json.dumps(history, indent=1))

    history = [h for h in history if h["train_loss"] is not None]  # drop the --finetune starting line
    epochs = [h["epoch"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="classification accuracy")
    axes[1].plot(epochs, [h["val_ap_fire"] for h in history], label="fire box AP@0.5")
    axes[1].plot(epochs, [h["val_ap_smoke"] for h in history], label="smoke box AP@0.5")
    axes[1].set(title="Validation metrics", xlabel="epoch", ylim=(0, 1.02)); axes[1].legend()
    figure.tight_layout()
    figure.savefig(curves_file, dpi=130)
    print("best validation score:", round(best_score, 4), "| saved", save_to)


if __name__ == "__main__":
    main()
