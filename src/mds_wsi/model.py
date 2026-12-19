"""Classification models for WSI-based cMDS diagnosis (EfficientNet-B0, Swin, timm/torchvision)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tv_models


def _build_torchvision_backbone(model_name: str, pretrained: bool) -> tuple[nn.Module, int, nn.Module]:
    name = model_name.lower()
    if name in {"efficientnet_b0", "efficientnet-b0"}:
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = tv_models.efficientnet_b0(weights=weights)
        feat_dim = net.classifier[1].in_features
        cam_layer = net.features[-1]
        net.classifier = nn.Identity()
        return net, feat_dim, cam_layer

    if name in {"swin_small_patch4_window7_224", "swin_s"}:
        weights = tv_models.Swin_S_Weights.DEFAULT if pretrained else None
        net = tv_models.swin_s(weights=weights)
        feat_dim = net.head.in_features
        cam_layer = net.features[-1]
        net.head = nn.Identity()
        return net, feat_dim, cam_layer

    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        net = tv_models.resnet18(weights=weights)
        feat_dim = net.fc.in_features
        cam_layer = net.layer4[-1]
        net.fc = nn.Identity()
        return net, feat_dim, cam_layer

    if name in {"resnet50", "resnet50d"}:
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        net = tv_models.resnet50(weights=weights)
        feat_dim = net.fc.in_features
        cam_layer = net.layer4[-1]
        net.fc = nn.Identity()
        return net, feat_dim, cam_layer

    raise KeyError(model_name)


def build_feature_backbone(model_name: str, pretrained: bool = True) -> tuple[nn.Module, int, nn.Module | None]:
    """Create pooled feature extractor using `timm` when available, with `torchvision` fallback."""
    try:
        import timm

        backbone = timm.create_model(model_name, num_classes=0, pretrained=pretrained)
        cam_layer: nn.Module | None = None
        for attr in ("conv_head", "layer4", "features", "layers"):
            if hasattr(backbone, attr):
                mod = getattr(backbone, attr)
                cam_layer = mod[-1] if isinstance(mod, nn.Sequential) else mod
                break
        return backbone, int(backbone.num_features), cam_layer
    except ImportError:
        pass

    try:
        return _build_torchvision_backbone(model_name, pretrained=pretrained)
    except KeyError as exc:
        raise ValueError(
            f"Backbone {model_name!r} requires `timm` (`pip install timm`). "
            "Built-in torchvision fallbacks: efficientnet_b0, swin_small_patch4_window7_224, resnet18, resnet50."
        ) from exc


class MDSClassifier(nn.Module):
    """Multi-head WSI classifier predicting `anemia` and `cMDS` with optional clinical covariate input.

    Follows Section 2.2 of Kaji et al. (Leukemia Research, 2025):
    - Pretrained EfficientNet-B0 (or Swin Transformer) feature extractor
    - Optional external `anemia` indicator appended immediately before the FC classification heads
    - `update_mode='BN'` updates only normalization layers in the backbone + classification heads
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        update_mode: str = "BN",
        hidden_dim: int = 512,
        out_dim: int = 2,
        num_heads: int = 2,
        pretrained: bool = True,
        num_external: int = 0,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.update_mode = update_mode
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_external = int(num_external)
        self.dropout = float(dropout)

        self.backbone, feat_dim, self.gradcam_layer = build_feature_backbone(
            model_name=model_name,
            pretrained=pretrained,
        )
        self.in_features = feat_dim + self.num_external

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.BatchNorm1d(self.in_features),
                nn.Dropout(p=self.dropout),
                nn.Linear(self.in_features, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=self.dropout),
                nn.Linear(self.hidden_dim, out_dim),
            )
            for _ in range(self.num_heads)
        ])

        self._configure_trainable_parameters()

    def _configure_trainable_parameters(self) -> None:
        norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)
        if self.update_mode == "head":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif self.update_mode == "BN":
            for p in self.backbone.parameters():
                p.requires_grad = False
            for module in self.backbone.modules():
                if isinstance(module, norm_types):
                    for p in module.parameters():
                        p.requires_grad = True
        elif self.update_mode == "all":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown update_mode {self.update_mode!r}; expected 'BN', 'head', or 'all'.")

        for p in self.heads.parameters():
            p.requires_grad = True

    @property
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x_img: torch.Tensor, x_ext: torch.Tensor | None = None) -> list[torch.Tensor]:
        h = self.backbone(x_img)
        if self.num_external > 0:
            if x_ext is None:
                x_ext = torch.zeros((h.size(0), self.num_external), dtype=h.dtype, device=h.device)
            else:
                x_ext = x_ext.to(dtype=h.dtype, device=h.device)
                if x_ext.ndim == 1:
                    x_ext = x_ext.unsqueeze(1)
            h = torch.cat([h, x_ext], dim=1)
        return [head(h) for head in self.heads]

    def forward_mds_logits(self, x_img: torch.Tensor, x_ext: torch.Tensor | None = None) -> torch.Tensor:
        """Return logits for the cMDS head (index 1) for Grad-CAM++ attribution."""
        return self.forward(x_img, x_ext)[1]
