"""
Энкодер на базе EfficientNet (через библиотеку timm), с выводом
промежуточных карт признаков на нескольких уровнях для skip-connections.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


class EfficientNetEncoder(nn.Module):
    def __init__(self, name: str = "efficientnet_b2", pretrained: bool = True):
        super().__init__()
        if timm is None:
            raise ImportError("Нужен пакет timm: pip install timm")

        # features_only=True отдаёт список карт признаков на разных уровнях
        # downsampling'а — это и есть skip-connections для декодера.
        self.backbone = timm.create_model(
            name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),  # 4 уровня, достаточно для U-Net-декодера
        )
        self.out_channels = self.backbone.feature_info.channels()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Возвращает список карт признаков от мелкого к крупному уровню
        (features[0] — самое высокое разрешение из выбранных, features[-1] — самое низкое)."""
        return self.backbone(x)


if __name__ == "__main__":
    enc = EfficientNetEncoder(pretrained=False)
    dummy = torch.randn(2, 3, 512, 512)
    feats = enc(dummy)
    print("Каналы на каждом уровне:", enc.out_channels)
    for i, f in enumerate(feats):
        print(f"feature[{i}] shape:", f.shape)
