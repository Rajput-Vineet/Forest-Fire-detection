"""Step 4: the loss, i.e. the single number that says how wrong the network is.

total = classification loss + objectness loss + box loss

Training means repeatedly nudging the weights so this number goes down.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_BOX, LAMBDA_NOOBJ


class FireLoss(nn.Module):
    def __init__(self, class_weights):
        super().__init__()
        # Rare classes get a larger weight so the network cannot score well by
        # favouring the biggest class (pre-evening fire is ~half of the data).
        self.register_buffer("class_weights", class_weights)

    def forward(self, class_scores, grid, labels, target):
        batch = class_scores.shape[0]

        # 1. Classification: cross-entropy between the 4 scores and the true class.
        class_loss = F.cross_entropy(class_scores, labels, weight=self.class_weights)

        # 2. Objectness: for every cell, "is a fire centred here?" (yes/no).
        has_fire = target[:, 0]
        cell_loss = F.binary_cross_entropy_with_logits(grid[:, 0], has_fire, reduction="none")
        cell_weight = torch.where(has_fire == 1, 1.0, LAMBDA_NOOBJ)
        object_loss = (cell_loss * cell_weight).sum() / batch

        # 3. Box: only for cells that really contain a fire, compare the predicted
        #    x, y, w, h with the true ones. Square roots on w and h make an error of
        #    a few pixels count more on a small fire than on a large one.
        fire_cells = has_fire == 1
        predicted = torch.sigmoid(grid[:, 1:]).permute(0, 2, 3, 1)[fire_cells]
        true = target[:, 1:].permute(0, 2, 3, 1)[fire_cells]
        position_error = ((predicted[:, :2] - true[:, :2]) ** 2).sum()
        size_error = ((torch.sqrt(predicted[:, 2:] + 1e-6) - torch.sqrt(true[:, 2:])) ** 2).sum()
        box_loss = LAMBDA_BOX * (position_error + size_error) / batch

        total = class_loss + object_loss + box_loss
        parts = {"class": class_loss.item(), "object": object_loss.item(), "box": box_loss.item()}
        return total, parts
