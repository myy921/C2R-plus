"""Classifier factories. Inputs are channel-normalized RGB images."""

import torch
from torch import nn


class ConvNet(nn.Module):
    """Width-128 ConvNet with 3, 4, or 5 instance-normalized blocks."""

    def __init__(self, num_classes: int, image_size: int):
        super().__init__()
        depths = {32: 3, 64: 4, 128: 5}
        if image_size not in depths:
            raise ValueError(f"ConvNet supports inputs of 32, 64 or 128 pixels; got {image_size}")
        blocks = []
        in_channels = 3
        for _ in range(depths[image_size]):
            blocks.extend([
                nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
                nn.InstanceNorm2d(128, affine=True),
                nn.ReLU(),
                nn.AvgPool2d(kernel_size=2),
            ])
            in_channels = 128
        self.features = nn.Sequential(*blocks)
        # The resolution-dependent depth leaves a 4 x 4 feature map at every size.
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.features(images).flatten(1)
        return self.classifier(embedding), embedding

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(images)[0]


class ResNet18(nn.Module):
    """Torchvision ResNet-18, randomly initialized; return its pooled embedding."""

    def __init__(self, num_classes: int):
        super().__init__()
        from torchvision.models import resnet18

        model = resnet18(weights=None, num_classes=num_classes)
        self.features = nn.Sequential(*list(model.children())[:-1])
        self.classifier = model.fc

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.features(images).flatten(1)
        return self.classifier(embedding), embedding

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(images)[0]


class TransferCNN(nn.Module):
    """Small-image AlexNet and VGG-11 used for training on frozen canvases."""

    def __init__(self, name, num_classes, image_size):
        super().__init__()
        layers = []
        inputs = 3
        if name == "alexnet":
            for i, (width, kernel) in enumerate(((128, 5), (192, 5), (256, 3), (192, 3), (192, 3))):
                layers.extend([nn.Conv2d(inputs, width, kernel, padding=kernel // 2), nn.ReLU()])
                if i in (0, 1, 4):
                    layers.append(nn.MaxPool2d(2))
                inputs = width
            features = inputs * (image_size // 8) ** 2
        else:
            for widths in ((64,), (128,), (256, 256), (512, 512), (512, 512)):
                for width in widths:
                    layers.extend([nn.Conv2d(inputs, width, 3, padding=1),
                                   nn.GroupNorm(width, width), nn.ReLU()])
                    inputs = width
                layers.append(nn.MaxPool2d(2))
            layers.append(nn.AdaptiveAvgPool2d(1))
            features = inputs
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(features, num_classes)

    def forward_with_features(self, images):
        features = self.features(images).flatten(1)
        return self.classifier(features), features

    def forward(self, images):
        return self.forward_with_features(images)[0]


class ViTTiny(nn.Module):
    """ViT-T at native image size, with 4-pixel patches and a CLS embedding."""

    def __init__(self, num_classes, image_size):
        super().__init__()
        from torchvision.models.vision_transformer import VisionTransformer

        self.network = VisionTransformer(image_size=image_size, patch_size=4, num_layers=12,
                                         num_heads=3, hidden_dim=192, mlp_dim=768,
                                         num_classes=num_classes)

    def forward_with_features(self, images):
        tokens = self.network._process_input(images)
        cls = self.network.class_token.expand(tokens.shape[0], -1, -1)
        features = self.network.encoder(torch.cat((cls, tokens), dim=1))[:, 0]
        return self.network.heads(features), features

    def forward(self, images):
        return self.network(images)


def make_model(architecture: str, num_classes: int, image_size: int) -> nn.Module:
    if num_classes < 2:
        raise ValueError("Classification requires at least two classes")
    key = architecture.lower().replace("-", "").replace("_", "")
    if key == "convnet":
        return ConvNet(num_classes, image_size)
    if key == "resnet18":
        return ResNet18(num_classes)
    if key in ("alexnet", "vgg11"):
        return TransferCNN(key, num_classes, image_size)
    if key in ("vittiny", "vitt"):
        return ViTTiny(num_classes, image_size)
    raise ValueError(f"Unknown architecture {architecture!r}. Choose convnet, resnet18, vgg11, alexnet or vit-tiny.")
