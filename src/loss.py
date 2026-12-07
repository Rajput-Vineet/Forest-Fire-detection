"""Step 4: the loss, i.e. the single number that says how wrong the network is.

total = classification loss + objectness loss + box loss

Training means repeatedly nudging the weights so this number goes down.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GRID_H, GRID_W, LAMBDA_BOX, LAMBDA_NOOBJ, OBJECTS


def corners(cells):
    """(x offset, y offset, w, h) -> (x1, y1, x2, y2). A predicted box and its true box
    always belong to the same cell, so the cell's own position cancels out."""
    cx, cy = cells[:, 0] / GRID_W, cells[:, 1] / GRID_H
    w, h = cells[:, 2], cells[:, 3]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def generalised_iou(predicted, true):
    """IoU = overlap area / combined area of two boxes (1 = identical, 0 = apart).
    The 'generalised' version also subtracts a penalty for the empty space in the
    smallest box enclosing both, so two boxes that do not touch at all still get a
    useful signal about how far apart they are."""
    px1, py1, px2, py2 = corners(predicted)
    tx1, ty1, tx2, ty2 = corners(true)
    overlap = ((torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0) *
               (torch.min(py2, ty2) - torch.max(py1, ty1)).clamp(min=0))
    union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - overlap + 1e-7
    enclosing = ((torch.max(px2, tx2) - torch.min(px1, tx1)) *
                 (torch.max(py2, ty2) - torch.min(py1, ty1)) + 1e-7)
    return overlap / union - (enclosing - union) / enclosing


class FireLoss(nn.Module):
    def forward(self, class_scores, grid, labels, known, target):
        batch = class_scores.shape[0]
        grid = grid.float().view(batch, len(OBJECTS), 5, GRID_H, GRID_W)
        target = target.view(batch, len(OBJECTS), 5, GRID_H, GRID_W)

        # 1. Classification: two yes/no questions per image (smoke? fire?).
        #    'known' switches the smoke question off for images without smoke labels.
        question_loss = F.binary_cross_entropy_with_logits(class_scores.float(), labels, reduction="none")
        class_loss = (question_loss * known).sum() / known.sum()

        # 2. Objectness: for every cell, "is a smoke / fire box centred here?".
        has_object = target[:, :, 0]
        cell_loss = F.binary_cross_entropy_with_logits(grid[:, :, 0], has_object, reduction="none")
        cell_weight = torch.where(has_object == 1, 1.0, LAMBDA_NOOBJ) * known[:, :, None, None]
        object_loss = (cell_loss * cell_weight).sum() / batch

        # 3. Box: only for cells that really contain an object, how badly does the
        #    predicted box overlap the true one?
        object_cells = has_object == 1
        predicted = torch.sigmoid(grid[:, :, 1:]).permute(0, 1, 3, 4, 2)[object_cells]
        true = target[:, :, 1:].permute(0, 1, 3, 4, 2)[object_cells]
        box_loss = LAMBDA_BOX * (1.0 - generalised_iou(predicted, true)).sum() / batch

        total = class_loss + object_loss + box_loss
        parts = {"class": class_loss.item(), "object": object_loss.item(), "box": box_loss.item()}
        return total, parts
