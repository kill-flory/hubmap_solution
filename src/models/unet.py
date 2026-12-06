"""
Полная модель: EfficientNet-энкодер + ASPP-бутылочное горлышко + U-Net-декодер.
См. заметку "03 Архитектура сети" в Obsidian-конспекте для схемы.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoder import EfficientNetEncoder
from src.models.decoder import UnetDecoder


class HubmapUNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "efficientnet_b2",
        pretrained: bool = True,
        aspp_dilations: list[int] | None = None,
        decoder_channels: list[int] | None = None,
        num_classes: int = 1,
    ):
        super().__init__()
        aspp_dilations = aspp_dilations or [1, 6, 12, 18]
        decoder_channels = decoder_channels or [256, 128, 64, 32]

        self.encoder = EfficientNetEncoder(name=encoder_name, pretrained=pretrained)
        self.decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            aspp_dilations=aspp_dilations,
            decoder_channels=decoder_channels,
        )
        self.head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        features = self.encoder(x)
        decoded = self.decoder(features)
        logits = self.head(decoded)

        # подгоняем выход под исходный размер входа (декодер может давать чуть другое разрешение)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

        return logits  # сырые логиты; sigmoid применяется в loss/metrics или при инференсе

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def build_model_from_config(cfg) -> HubmapUNet:
    """Удобный конструктор модели прямо из объекта конфига (см. src/utils/config.py)."""
    return HubmapUNet(
        encoder_name=cfg.model.encoder_name,
        pretrained=cfg.model.pretrained,
        aspp_dilations=list(cfg.model.aspp_dilations),
        decoder_channels=list(cfg.model.decoder_channels),
    )


if __name__ == "__main__":
    model = HubmapUNet(pretrained=False)
    dummy = torch.randn(1, 3, 512, 512)
    out = model(dummy)
    n_params = sum(p.numel() for p in model.parameters())
    print("Выходная форма:", out.shape)
    print(f"Число параметров: {n_params:,}")
