# extract_features_train_ocsvm.py
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.video_dataset import VideoFolderDataset
from models.video_cnn_lstm import CNNLSTMVideoClassifier

from sklearn.svm import OneClassSVM
import joblib


DATA_ROOT = "data"
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
MODEL_PATH = "best_model.pth"              # trained CNN+LSTM
OCSVM_PATH = "anomaly_ocsvm.pkl"          # output file

SEQUENCE_LENGTH = 16
BATCH_SIZE = 4
NUM_WORKERS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_normal_dataloader():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = VideoFolderDataset(
        TRAIN_DIR,
        sequence_length=SEQUENCE_LENGTH,
        transform=transform
    )

    # class_to_idx is {"normal": 0, "distress": 1}
    # We'll filter to keep only label == 0 (normal)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    return loader, dataset.class_to_idx


def main():
    print(f"Using device: {DEVICE}")

    loader, class_to_idx = get_normal_dataloader()
    normal_label = class_to_idx.get("normal", 0)

    # Load trained CNN+LSTM
    model = CNNLSTMVideoClassifier(
        hidden_size=256,
        num_layers=1,
        num_classes=2,
        train_cnn=False
    )
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    all_feats = []

    with torch.no_grad():
        for frames, labels in loader:
            # frames: (B, T, C, H, W), labels: (B,)
            mask = (labels == normal_label)
            if mask.sum().item() == 0:
                continue

            frames = frames[mask]  # only normal clips
            if frames.size(0) == 0:
                continue

            feats = model.extract_features(frames, device=DEVICE)  # (B_normals, hidden_size)
            all_feats.append(feats.numpy())

    if not all_feats:
        raise RuntimeError("No normal features extracted. Check your training data.")

    X_normal = np.concatenate(all_feats, axis=0)  # (N, hidden_size)
    print(f"Extracted normal feature vectors: {X_normal.shape}")

    # Train One-Class SVM as anomaly detector
    print("Training One-Class SVM on normal features...")
    ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.05)
    ocsvm.fit(X_normal)

    joblib.dump(ocsvm, OCSVM_PATH)
    print(f"✅ Saved One-Class SVM model to {OCSVM_PATH}")


if __name__ == "__main__":
    main()
