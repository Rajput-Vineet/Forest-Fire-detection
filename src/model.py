"""Step 3: the network. One shared backbone, two heads.

                                     +--> classification head --> smoke? fire?
    image --> ResNet-18 backbone ----|
              (pretrained)           +--> detection head ------> 18 x 24 grid of boxes

TRANSFER LEARNING. The backbone is ResNet-18, a standard 18-layer network that was
already trained on ImageNet (1.2 million everyday photos, 1000 kinds of object). It
has therefore already learned general visual features: edges, textures, colours,
shapes. We keep those weights as the starting point and only fine-tune them, instead
of learning to see from zero using fire pictures alone. That is why the model copes
far better with photos unlike anything in our training set. The two heads are ours
and start from random values.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from config import OBJECTS


def conv_block(in_channels, out_channels, kernel_size=3):
    """Conv -> BatchNorm -> ReLU: the basic building unit of the heads."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class FireNet(nn.Module):
    def __init__(self, pretrained=False):
        """pretrained=True downloads the ImageNet weights (used once, when training
        starts). Afterwards our own saved weights are loaded on top, so it is False."""
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # ResNet-18 without its final 1000-class layer. Sizes are for a 288 x 384 input.
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)  # 72 x 96
        self.layer1 = resnet.layer1    # 72 x 96,  64 channels
        self.layer2 = resnet.layer2    # 36 x 48, 128 channels
        self.layer3 = resnet.layer3    # 18 x 24, 256 channels  <- fine detail, the detection grid
        self.layer4 = resnet.layer4    #  9 x 12, 512 channels  <- most abstract view of the image

        # The pretrained weights expect images normalised with these ImageNet statistics.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Classification head: average the deepest feature map into 512 numbers that
        # summarise the whole image, then output two scores: smoke yes/no, fire yes/no.
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, len(OBJECTS)),
        )

        # Detection head: works on the 18 x 24 grid. It combines layer3 (sharp, knows
        # exactly where things are) with layer4 enlarged to the same size (blurry, but
        # knows what things are). Output: 5 numbers per cell for smoke and 5 for fire.
        self.reduce = conv_block(512, 256, kernel_size=1)
        self.detector = nn.Sequential(
            conv_block(512, 256),
            nn.Conv2d(256, 5 * len(OBJECTS), kernel_size=1),
        )
        # Start with every cell saying "almost certainly nothing here" (sigmoid(-4) = 0.02),
        # which matches reality: nearly all cells are empty.
        for object_id in range(len(OBJECTS)):
            nn.init.constant_(self.detector[-1].bias[5 * object_id], -4.0)

    def forward(self, images, with_evidence=False):
        x = (images - self.mean) / self.std
        x = self.layer2(self.layer1(self.stem(x)))
        detail = self.layer3(x)
        deep = self.layer4(detail)

        class_scores = self.classifier(deep)
        enlarged = F.interpolate(self.reduce(deep), size=detail.shape[-2:], mode="nearest")
        grid = self.detector(torch.cat([detail, enlarged], dim=1))
        if with_evidence:
            return class_scores, grid, self.evidence_maps(deep)
        return class_scores, grid

    def evidence_maps(self, deep):
        """WHERE the classifier saw smoke and fire (a "class activation map").

        The classifier averages the 9 x 12 map and then applies one linear layer. Because
        both steps are linear, the order can be swapped: apply the linear layer to each of
        the 108 cells separately and you get that cell's own vote for smoke and for fire.
        The average of those votes (plus the bias) is exactly the classifier's score.
        Returns 2 x 9 x 12 per image: positive = this part of the image argues for it."""
        weights = self.classifier[-1].weight          # 2 x 512
        return torch.einsum("kc,bchw->bkhw", weights, deep)

    def backbone_parameters(self):
        for part in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from part.parameters()

    def head_parameters(self):
        for part in (self.classifier, self.reduce, self.detector):
            yield from part.parameters()


if __name__ == "__main__":
    from config import IMG_H, IMG_W
    model = FireNet()
    class_scores, grid = model(torch.zeros(2, 3, IMG_H, IMG_W))
    print("class scores:", tuple(class_scores.shape))
    print("detection grid:", tuple(grid.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
