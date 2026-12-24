import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights, MobileNet_V3_Large_Weights, EfficientNet_B0_Weights, DenseNet121_Weights

class TransferResNet18(nn.Module):

    def __init__(self, num_classes=4, pretrained=True):

        super().__init__()

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        self.backbone = models.resnet18(
            weights=weights
        )

        in_features = (
            self.backbone.fc.in_features
        )

        self.backbone.fc = nn.Sequential(

            nn.Dropout(0.3),

            nn.Linear(
                in_features,
                num_classes
            )
        )

    def forward(self, x):

        return self.backbone(x)

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Freeze running statistics in
            # non-trainable BatchNorm layers

            for module in self.backbone.modules():

                if isinstance(
                    module, nn.BatchNorm2d
                ):

                    if not any(
                        p.requires_grad
                        for p in module.parameters()
                    ):

                        module.eval()

        return self

class UniversalTransferModel(nn.Module):

    def __init__(
        self,
        architecture,
        num_classes=4,
        pretrained=True
    ):

        super().__init__()

        self.architecture = architecture

        # MobileNetV3-Large
        if architecture == "mobilenet_v3_large":

            weights = (
                MobileNet_V3_Large_Weights.IMAGENET1K_V2
                if pretrained else None
            )

            self.backbone = models.mobilenet_v3_large(
                weights=weights
            )

            in_features = (
                self.backbone.classifier[-1].in_features
            )

            self.backbone.classifier[-1] = nn.Linear(
                in_features,
                num_classes
            )

        # EfficientNet-B0
        elif architecture == "efficientnet_b0":

            weights = (
                EfficientNet_B0_Weights.IMAGENET1K_V1
                if pretrained else None
            )

            self.backbone = models.efficientnet_b0(
                weights=weights
            )

            in_features = (
                self.backbone.classifier[-1].in_features
            )

            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, num_classes)
            )

        # DenseNet121
        elif architecture == "densenet121":

            weights = (
                DenseNet121_Weights.IMAGENET1K_V1
                if pretrained else None
            )

            self.backbone = models.densenet121(
                weights=weights
            )

            in_features = (
                self.backbone.classifier.in_features
            )

            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, num_classes)
            )

        else:

            raise ValueError(
                f"Unsupported architecture: {architecture}"
            )

    def forward(self, x):

        return self.backbone(x)

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Keep frozen feature modules in evaluation mode.
            # This also controls frozen BatchNorm and stochastic depth.
            for module in self.backbone.features.modules():

                parameters = list(module.parameters())

                if parameters and not any(
                    p.requires_grad for p in parameters
                ):
                    module.eval()

        return self

GLOBAL_MODELS = {
    "E02_ResNet18": "resnet18",
    "E03_MobileNetV3_Large": "mobilenet_v3_large",
    "E04_EfficientNet_B0": "efficientnet_b0",
    "E05_DenseNet121": "densenet121",
}

def build_global(experiment):
    architecture = GLOBAL_MODELS[experiment]
    if architecture == "resnet18":
        return TransferResNet18(pretrained=False)
    return UniversalTransferModel(architecture, pretrained=False)

def cam_layer(model, experiment):
    if GLOBAL_MODELS[experiment] == "resnet18":
        return model.backbone.layer4[-1]
    return model.backbone.features[-1]
