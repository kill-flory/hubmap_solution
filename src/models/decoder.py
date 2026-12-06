"""
Декодер U-Net-типа со skip-connections + ASPP-блок в бутылочном горлышке.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling — несколько параллельных dilated-свёрток
    с разным dilation rate, объединённых в один выход. Захватывает контекст
    разного масштаба без уменьшения пространственного разрешения."""

    def __init__(self, in_channels: int, out_channels: int, dilations: list[int]):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=3,
                        padding=d, dilation=d, bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for d in dilations
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * len(dilations), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        x = torch.cat(branch_outputs, dim=1)
        return self.project(x)


class DecoderBlock(nn.Module):
    """Один шаг декодера: upsample -> конкатенация со skip-картой -> 2 свёртки."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class UnetDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: list[int],   # от мелкого к крупному уровню, напр. [24, 48, 120, 352]
        aspp_dilations: list[int],
        decoder_channels: list[int],   # напр. [256, 128, 64, 32]
    ):
        super().__init__()
        bottleneck_in = encoder_channels[-1]
        bottleneck_out = decoder_channels[0]

        self.aspp = ASPP(bottleneck_in, bottleneck_out, aspp_dilations)

        # skip-каналы берём в обратном порядке (от самого глубокого к самому мелкому)
        skip_channels = list(reversed(encoder_channels[:-1])) + [0]  # последний блок без skip
        in_channels = [bottleneck_out] + decoder_channels[:-1]

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(in_ch, skip_ch, out_ch)
                for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, decoder_channels)
            ]
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        # features: от мелкого к крупному уровню (как отдаёт EfficientNetEncoder)
        x = self.aspp(features[-1])
        skips = list(reversed(features[:-1])) + [None]

        for block, skip in zip(self.blocks, skips):
            x = block(x, skip)

        return x
