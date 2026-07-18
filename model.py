# src/model.py

import torch.nn as nn
import torchvision.models as models


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(#以下相当于backbone
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):#展平
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):

    if model_name == "vgg16_bn":
        model = models.vgg16_bn(
            weights=models.VGG16_BN_Weights.DEFAULT if pretrained else None
        )

        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False

        model.classifier[6] = nn.Linear(4096, num_classes)


    elif model_name == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        )

        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)


    elif model_name == "convnext_base":
        model = models.convnext_base(
            weights=models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        )

        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False

        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)


    elif model_name == "simple_cnn":
        model = SimpleCNN(num_classes=num_classes)


    else:
        raise ValueError(f"Model {model_name} not implemented")

    return model
