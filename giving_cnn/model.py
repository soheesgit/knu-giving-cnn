"""Convolution → ReLU → Pooling을 직접 구성한 소형 CNN."""

import torch
from torch import nn


class GivingCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        blocks = []
        for in_channels, out_channels in [(3, 32), (32, 64), (64, 128)]:
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ])
        # 32×32 → 16×16 → 8×8 → 4×4. 채널 수는 3 → 32 → 64 → 128.
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 학습 시 softmax를 적용하지 않는다. CrossEntropyLoss가 logits를 받는다.
        return self.classifier(self.features(images))
