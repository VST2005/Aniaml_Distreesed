# models/resnet_lstm_feature.py

import torch
import torch.nn as nn
from torchvision import models


class ResNetLSTMFeatureExtractor(nn.Module):
    """
    ResNet18 (frame-level features) + LSTM (temporal aggregation).
    Input: frames tensor of shape (T, C, H, W)
    Output: video-level feature vector of shape (hidden_size,)
    """

    def __init__(self, hidden_size=256, num_layers=1, train_cnn=False):
        super().__init__()

        # Pretrained ResNet18 backbone
        base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Remove final fc layer: keep up to avgpool
        self.cnn_backbone = nn.Sequential(*list(base_model.children())[:-1])
        self.feature_dim = 512

        # Optionally freeze CNN
        if not train_cnn:
            for p in self.cnn_backbone.parameters():
                p.requires_grad = False

        # LSTM over sequence of frame features
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # (batch, seq, feat)
        )

        self.hidden_size = hidden_size

    def forward(self, frames):
        """
        frames: (T, C, H, W)
        returns: (hidden_size,) video-level feature
        """
        if frames.dim() != 4:
            raise ValueError(f"Expected frames of shape (T, C, H, W), got {frames.shape}")

        T, C, H, W = frames.shape
        # Prepare batch dimension
        x = frames  # (T, C, H, W)
        # Pass each frame through CNN
        x = self.cnn_backbone(x)          # (T, 512, 1, 1)
        x = x.view(T, self.feature_dim)   # (T, 512)
        x = x.unsqueeze(0)                # (1, T, 512) as batch of size 1

        lstm_out, (hn, cn) = self.lstm(x)   # hn: (num_layers, 1, hidden_size)
        last_hidden = hn[-1, 0, :]          # (hidden_size,)

        return last_hidden

    def extract_feature(self, frames, device=None):
        """
        Convenience method for inference / feature extraction.
        frames: (T, C, H, W) tensor
        returns: numpy array (hidden_size,)
        """
        if device is not None:
            self.to(device)
            frames = frames.to(device)

        self.eval()
        with torch.no_grad():
            feat = self.forward(frames)     # (hidden_size,)

        return feat.cpu().numpy()
