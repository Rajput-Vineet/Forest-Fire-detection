"""Step 3: the network. One shared backbone, two heads.

                              +--> classification head --> 4 class scores
    image --> backbone -------|
              (features)      +--> detection head ------> 18 x 24 grid of boxes

The backbone learns general visual features (edges, colours, glow, texture).
Both heads read the same features, so the model looks at an image only once and
answers two questions: "which of the 4 situations is this?" and "where is the fire?".
"""
import torch
import torch.nn as nn

from config import CLASSES


def conv_block(in_channels, out_channels):
    """Conv -> BatchNorm -> LeakyReLU: the basic building unit.
    Conv finds patterns, BatchNorm keeps the numbers in a stable range so training
    is smooth, LeakyReLU adds the non-linearity that lets the network learn
    anything more complex than a straight line."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.1, inplace=True),
    )


class FireNet(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        pool = lambda: nn.MaxPool2d(2)  # halves width and height
        # Channels grow (16 -> 256) while the image shrinks (288x384 -> 18x24):
        # fewer positions, but a richer description of each one.
        self.backbone = nn.Sequential(
            conv_block(3, 16), pool(),                               # 144 x 192
            conv_block(16, 32), pool(),                              #  72 x  96
            conv_block(32, 64), conv_block(64, 64), pool(),          #  36 x  48
            conv_block(64, 128), conv_block(128, 128), pool(),       #  18 x  24
            conv_block(128, 256), conv_block(256, 256),              #  18 x  24
        )
        # Classification: average the feature map into one 256-number summary of
        # the whole image, then a linear layer gives one score per class.
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
        # Detection: keep the 18 x 24 layout and output 5 numbers for every cell:
        # objectness, x, y, w, h (see dataset.encode_boxes for their meaning).
        self.detector = nn.Sequential(
            conv_block(256, 128),
            nn.Conv2d(128, 5, kernel_size=1),
        )
        # Start with every cell saying "almost certainly no fire" (sigmoid(-4) = 0.02),
        # which matches reality: nearly all cells are empty.
        nn.init.constant_(self.detector[-1].bias[0], -4.0)

    def forward(self, images):
        features = self.backbone(images)
        return self.classifier(features), self.detector(features)


if __name__ == "__main__":
    from config import IMG_H, IMG_W
    model = FireNet()
    class_scores, grid = model(torch.zeros(2, 3, IMG_H, IMG_W))
    print("class scores:", tuple(class_scores.shape))
    print("detection grid:", tuple(grid.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
