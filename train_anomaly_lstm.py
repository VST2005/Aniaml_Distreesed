# train_anomaly_lstm.py

import os
import cv2
import numpy as np
import torch
from torchvision import transforms
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import joblib

from models.resnet_lstm_feature import ResNetLSTMFeatureExtractor

# ------------ CONFIG ------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")  # your .mp4 folder
MODEL_BUNDLE_PATH = os.path.join(PROJECT_ROOT, "anomaly_lstm_ocsvm.pkl")
FEATURE_EXTRACTOR_WEIGHTS = os.path.join(PROJECT_ROOT, "resnet_lstm_feature.pth")

FPS_SKIP = 5          # sample every Nth frame
MAX_FRAMES = 64       # max frames per video
HIDDEN_SIZE = 256     # LSTM hidden size
NUM_LAYERS = 1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -------------------------------


def extract_video_frames(video_path, fps_skip=5, max_frames=64):
    """
    Extract a subset of frames from a video.
    Returns list of numpy arrays (H, W, C) in RGB.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"⚠️ Could not open video: {video_path}")
        return []

    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % fps_skip == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            if len(frames) >= max_frames:
                break
        count += 1

    cap.release()
    return frames


def main():
    print(f"📁 Using video folder: {VIDEO_DIR}")
    if not os.path.isdir(VIDEO_DIR):
        raise RuntimeError(f"VIDEO_DIR does not exist: {VIDEO_DIR}")

    video_files = [
        f for f in os.listdir(VIDEO_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    # Sort numerically if filenames are numbers like "1.mp4", "2.mp4", etc.
    video_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    if not video_files:
        raise RuntimeError(f"No video files found in {VIDEO_DIR}")

    print(f"🎬 Found {len(video_files)} videos.")

    # Initialize feature extractor (ResNet + LSTM)
    feature_extractor = ResNetLSTMFeatureExtractor(
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        train_cnn=False
    )
    feature_extractor.to(DEVICE)
    feature_extractor.eval()

    # Transform for frames
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    all_features = []
    used_videos = []

    for vf in video_files:
        video_path = os.path.join(VIDEO_DIR, vf)
        print(f"\n➡️ Processing: {vf}")

        raw_frames = extract_video_frames(
            video_path,
            fps_skip=FPS_SKIP,
            max_frames=MAX_FRAMES
        )

        if not raw_frames:
            print(f"⚠️ No frames extracted from {vf}, skipping.")
            continue

        frame_tensors = [transform(f) for f in raw_frames]
        frames_tensor = torch.stack(frame_tensors, dim=0)  # (T, C, H, W)

        # Extract LSTM-based video feature
        feat = feature_extractor.extract_feature(frames_tensor, device=DEVICE)  # (hidden_size,)
        all_features.append(feat)
        used_videos.append(vf)

    if not all_features:
        raise RuntimeError("No features extracted from any video. Check data and settings.")

    X = np.vstack(all_features)  # (N, hidden_size)
    print(f"\n✅ Extracted feature matrix shape: {X.shape}")

    # Scale features for SVM
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train One-Class SVM on LSTM features (assumed mostly normal)
    print("🧠 Training One-Class SVM on LSTM features...")
    ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.05)
    ocsvm.fit(X_scaled)

    # Save SVM + scaler
    bundle = {
        "scaler": scaler,
        "ocsvm": ocsvm,
        "used_videos": used_videos,
        "hidden_size": HIDDEN_SIZE,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    print(f"✅ Saved anomaly model bundle to: {MODEL_BUNDLE_PATH}")

    # Save feature extractor weights so prediction uses same LSTM & CNN
    torch.save(feature_extractor.state_dict(), FEATURE_EXTRACTOR_WEIGHTS)
    print(f"✅ Saved feature extractor weights to: {FEATURE_EXTRACTOR_WEIGHTS}")

    print("\n🎉 Training complete.")


if __name__ == "__main__":
    main()
