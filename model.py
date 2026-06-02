#!/usr/bin/env python3
"""
WideResNet from scratch — 10-class instrument audio classification.
No pretrained weights. ~20.7M parameters.

Architecture:
  stem: Conv2d(3, 64, 3) → BN → SiLU
  stage1: ResBlock(64,128,s=2) → ResBlock(128,128) → SE(128)
  stage2: ResBlock(128,256,s=2) → ResBlock(256,256) → SE(256)
  stage3: ResBlock(256,512,s=2) → ResBlock(512,512) → SE(512)
  stage4: ResBlock(512,512) → ResBlock(512,512) → SE(512)
  head: Pool → Flatten → Drop(0.4) → Linear(512,256) → SiLU → Drop(0.2) → Linear(256,10)

Input: (B, 3, 128, T) mel spectrogram [mel_dB, delta, delta²]
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.act   = nn.SiLU(inplace=True)
        self.skip  = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            ) if stride != 1 or in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, max(ch // r, 8)), nn.SiLU(inplace=True),
            nn.Linear(max(ch // r, 8), ch), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class WideResNet(nn.Module):
    def __init__(self, n_classes: int = 10, in_ch: int = 3, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResBlock(64, 128, stride=2), ResBlock(128, 128), SEBlock(128),
        )
        self.stage2 = nn.Sequential(
            ResBlock(128, 256, stride=2), ResBlock(256, 256), SEBlock(256),
        )
        self.stage3 = nn.Sequential(
            ResBlock(256, 512, stride=2), ResBlock(512, 512), SEBlock(512),
        )
        self.stage4 = nn.Sequential(
            ResBlock(512, 512), ResBlock(512, 512), SEBlock(512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 256), nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.head(x)
