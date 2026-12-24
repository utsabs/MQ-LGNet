import numpy as np
import torch
from torch import nn
from torchvision import models
from torchvision.models import MobileNet_V3_Large_Weights

class MQLGNet(nn.Module):

    def __init__(
        self,
        fusion_mode="quality_adaptive",
        num_classes=4,
        pretrained=True,
        classifier_dropout=0.2
    ):

        super().__init__()

        assert fusion_mode in [
            "fixed",
            "adaptive",
            "quality_adaptive"
        ]

        self.fusion_mode = fusion_mode

        self.architecture = "MQ-LGNet"

        self.feature_dim = 960

        self.quality_dim = 4

        weights = (

            MobileNet_V3_Large_Weights.IMAGENET1K_V2

            if pretrained

            else None
        )

        backbone = models.mobilenet_v3_large(
            weights=weights
        )

        # One shared feature extractor.

        self.features = backbone.features

        self.avgpool = backbone.avgpool

        # Retain MobileNetV3 classification head.

        head = backbone.classifier

        head[-1] = nn.Linear(

            head[-1].in_features,

            num_classes
        )

        for layer in head.modules():

            if isinstance(layer, nn.Dropout):

                layer.p = classifier_dropout

        self.classifier = nn.ModuleDict({

            "head": head
        })

        # ----------------------------------------------------
        # Learnable adaptive fusion gate
        # ----------------------------------------------------

        if fusion_mode != "fixed":

            gate_input_dim = (
                self.feature_dim * 2
            )

            if fusion_mode == "quality_adaptive":

                gate_input_dim += self.quality_dim

            self.classifier["gate"] = nn.Sequential(

                nn.Linear(gate_input_dim, 64),

                nn.ReLU(),

                nn.Linear(64, 1),

                nn.Sigmoid()
            )

            # Initialize the fusion weight to exactly 0.5.

            nn.init.zeros_(
                self.classifier["gate"][2].weight
            )

            nn.init.zeros_(
                self.classifier["gate"][2].bias
            )

    def encode(self, images):

        features = self.features(images)

        features = self.avgpool(features)

        return torch.flatten(
            features,
            start_dim=1
        )

    def forward(
        self,
        packed_images,
        return_details=False
    ):

        assert packed_images.ndim == 4

        assert packed_images.shape[1] == 10

        global_images = packed_images[:, :3]

        lung_images = packed_images[:, 3:6]

        quality = packed_images[:, 6:, 0, 0]

        batch_size = global_images.shape[0]

        # Concatenate along batch dimension.
        # Both views use exactly the same backbone.

        combined_images = torch.cat([

            global_images,

            lung_images

        ], dim=0)

        combined_features = self.encode(
            combined_images
        )

        global_features = combined_features[
            :batch_size
        ]

        lung_features = combined_features[
            batch_size:
        ]

        # ----------------------------------------------------
        # Fusion variants
        # ----------------------------------------------------

        if self.fusion_mode == "fixed":

            alpha = torch.full(

                (batch_size, 1),

                0.5,

                device=global_features.device,

                dtype=global_features.dtype
            )

        else:

            gate_inputs = [

                global_features,

                lung_features
            ]

            if self.fusion_mode == "quality_adaptive":

                gate_inputs.append(
                    quality.to(global_features.dtype)
                )

            alpha = self.classifier["gate"](

                torch.cat(
                    gate_inputs,
                    dim=1
                )
            )

        fused_features = (

            (1.0 - alpha) * global_features

            + alpha * lung_features
        )

        logits = self.classifier["head"](
            fused_features
        )

        if return_details:

            return {

                "logits": logits,

                "alpha": alpha,

                "global_features": global_features,

                "lung_features": lung_features,

                "fused_features": fused_features,

                "quality_features": quality
            }

        return logits

    def train(self, mode=True):

        super().train(mode)

        # Prevent frozen backbone modules from updating
        # BatchNorm running statistics.

        if mode:

            for module in self.features.children():

                trainable = any(

                    parameter.requires_grad

                    for parameter in module.parameters()
                )

                if not trainable:

                    module.eval()

        return self

def calculate_mask_quality(mask):

    mask = (
        np.asarray(mask) > 0
    ).astype(np.uint8)

    height, width = mask.shape

    area = float(mask.sum())

    coverage = area / (height * width)

    left_area = float(
        mask[:, :width // 2].sum()
    )

    right_area = float(
        mask[:, width // 2:].sum()
    )

    asymmetry = abs(
        left_area - right_area
    ) / max(area, 1.0)

    rows, cols = np.where(mask > 0)

    if len(rows) > 0:

        bbox_height = (
            rows.max() - rows.min() + 1
        )

        bbox_width = (
            cols.max() - cols.min() + 1
        )

        bbox_area = (
            bbox_height * bbox_width
        )

        bbox_fill = area / max(bbox_area, 1)

    else:

        bbox_fill = 0.0

    validity = float(
        0.10 <= coverage <= 0.85
    )

    quality = np.array([

        coverage,

        asymmetry,

        bbox_fill,

        validity

    ], dtype=np.float32)

    return np.clip(quality, 0.0, 1.0)
