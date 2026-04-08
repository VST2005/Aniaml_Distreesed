# models/video_cnn_lstm.py
import torch
import torch.nn as nn
from torchvision import models


class CNNLSTMVideoClassifier(nn.Module):
    def __init__(self, hidden_size=256, num_layers=1, num_classes=2, train_cnn=False):
        super().__init__()

        base_cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.cnn_backbone = nn.Sequential(*list(base_cnn.children())[:-1])  # (B, 512, 1, 1)
        self.feature_dim = 512

        if not train_cnn:
            for p in self.cnn_backbone.parameters():
                p.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size

    def forward_features(self, x):
        """
        x: (B, T, C, H, W)
        returns: (B, hidden_size)  – LSTM last hidden state (clip feature)
        """
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)

        features = self.cnn_backbone(x)         # (B*T, 512, 1, 1)
        features = features.view(b, t, self.feature_dim)  # (B, T, 512)

        lstm_out, _ = self.lstm(features)       # (B, T, hidden_size)
        last_out = lstm_out[:, -1, :]           # (B, hidden_size)
        return last_out

    def forward(self, x):
        """
        Normal forward for classification training.
        Returns logits: (B, num_classes)
        """
        feats = self.forward_features(x)        # (B, hidden_size)
        logits = self.fc(feats)                # (B, num_classes)
        return logits

    def extract_features(self, x, device=None):
        """
        Helper for inference / feature extraction.
        x: (B, T, C, H, W)
        returns: (B, hidden_size) on CPU tensor
        """
        if device is not None:
            x = x.to(device)
        self.eval()
        with torch.no_grad():
            feats = self.forward_features(x)    # (B, hidden_size)
        return feats.cpu()
