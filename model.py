from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models


def load_config(path: str | Path = "config.json") -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {
            "img_size": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "backbone": "resnet18",
            "pretrained": True,
            "dropout": 0.2,
            "court_size": [610, 1340],  # [width, height] quy ước đơn vị sân/ma trận
        }
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def normalize_batch(imgs: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    """Chuẩn hóa tensor ảnh (B, 3, H, W) đang ở [0, 1] theo mean/std trong config."""
    mean = torch.tensor(cfg["mean"], dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std


def _build_backbone(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
    name = backbone_name.lower()
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, feat_dim

    if name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, feat_dim

    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        feat_dim = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()
        return net, feat_dim

    raise ValueError(f"Backbone chưa hỗ trợ: {backbone_name}")


class BadmintonFootCNN(nn.Module):
    """CNN dự đoán tọa độ bàn chân vận động viên (x_norm, y_norm) trong [0, 1]."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim = _build_backbone(backbone_name, pretrained=pretrained)

        hidden_dim = max(64, feat_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        return self.head(features)

    @torch.no_grad()
    def predict_court_coords(
        self,
        imgs: torch.Tensor,
        cfg: dict[str, Any],
        heatmap_shape: tuple[int, int],
    ) -> torch.Tensor:
        """
        Trả về tọa độ (col_x, row_y) trên ma trận heatmap (H_map, W_map)
        để cộng dồn vào ma trận 0.
        """
        self.eval()
        norm_imgs = normalize_batch(imgs, cfg)
        coords_norm = self.forward(norm_imgs)  # (B, 2) trong [0, 1]

        h_map, w_map = heatmap_shape
        scale = torch.tensor([w_map - 1, h_map - 1], dtype=coords_norm.dtype, device=coords_norm.device)
        return coords_norm * scale
