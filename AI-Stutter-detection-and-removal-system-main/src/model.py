"""
Stutter Detection Models
- StutterCNN: 1D CNN for audio feature classification
- FusionNet: Lightweight fully-connected classifier (for embedded deployment)
"""

import torch
import torch.nn as nn


class StutterCNN(nn.Module):
    """
    1D CNN model for stutter detection from MFCC features.
    Input: (batch, 1, feature_dim)  where feature_dim = 3 * n_mfcc * max_len
    Output: (batch, 2) - binary classification [fluent, stutter]
    """

    def __init__(self, input_dim=768):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        # x shape: (batch, feature_dim) -> (batch, 1, feature_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.squeeze(-1)
        return self.classifier(x)


class FusionNet(nn.Module):
    """
    Lightweight fully-connected network for embedded deployment.
    Designed for post-quantization on edge devices.
    """

    def __init__(self, input_dim=768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 32),
            nn.ReLU(),

            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.layers(x)