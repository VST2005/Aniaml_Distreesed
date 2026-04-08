import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import joblib

# ------------ CONFIG ------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")  # folder with 1.mp4, 2.mp4, ...
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "anomaly_resnet_ocsvm.pkl")

FPS_SKIP = 5          # sample every N-th frame
MAX_FRAMES = 64       # max frames per video used
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -------------------------------


def get_resnet_feature_extractor():
    """
    Load pretrained ResNet18 and remove final classifier.
    """
    base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # remove last fc layer
    modules = list(base_model.children())[:-1]  # keep up to avgpool
    feature_extractor = nn.Sequential(*modules)
    feature_extractor.to(DEVICE)
    feature_extractor.eval()
    return feature_extractor


def extract_video_feature(video_path, feature_extractor, transform, fps_skip=5, max_frames=64):
    """
    Extract a single feature vector for a whole video:
    - sample frames
    - pass through ResNet
    - average frame-level features
    Returns: np.array of shape (512,)
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"⚠️ Could not open video: {video_path}")
        return None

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

    if len(frames) == 0:
        print(f"⚠️ No frames extracted from {video_path}")
        return None

    # transform frames to tensors
    frame_tensors = []
    for f in frames:
        f_t = transform(f)
        frame_tensors.append(f_t)

    batch = torch.stack(frame_tensors, dim=0).to(DEVICE)  # (T, C, H, W)

    with torch.no_grad():
        feats = feature_extractor(batch)        # (T, 512, 1, 1)
        feats = feats.view(feats.size(0), -1)   # (T, 512)

    # average over time
    vid_feat = feats.mean(dim=0).cpu().numpy()  # (512,)
    return vid_feat


def main():
    print(f"📁 Using video folder: {VIDEO_DIR}")
    if not os.path.isdir(VIDEO_DIR):
        raise RuntimeError(f"VIDEO_DIR does not exist: {VIDEO_DIR}")

    video_files = [
        f for f in os.listdir(VIDEO_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]
    video_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    if not video_files:
        raise RuntimeError(f"No video files found in {VIDEO_DIR}")

    print(f"🎬 Found {len(video_files)} videos.")

    # Setup model & transform
    feature_extractor = get_resnet_feature_extractor()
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
        path = os.path.join(VIDEO_DIR, vf)
        print(f"➡️ Processing: {vf}")
        feat = extract_video_feature(path, feature_extractor, transform,
                                     fps_skip=FPS_SKIP, max_frames=MAX_FRAMES)
        if feat is None:
            continue
        all_features.append(feat)
        used_videos.append(vf)

    if not all_features:
        raise RuntimeError("No features extracted from any video.")

    X = np.vstack(all_features)  # (N, 512)
    print(f"✅ Extracted feature matrix shape: {X.shape}")

    # Scale features (important for SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train One-Class SVM on these (assumed mostly normal) videos
    print("🧠 Training One-Class SVM on extracted features...")
    ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.05)
    ocsvm.fit(X_scaled)

    # Save model + scaler
    model_bundle = {
        "scaler": scaler,
        "ocsvm": ocsvm,
        "used_videos": used_videos,
    }
    joblib.dump(model_bundle, MODEL_OUT_PATH)
    print(f"✅ Saved anomaly model to: {MODEL_OUT_PATH}")
    print("🎉 Anomaly training complete.")


if __name__ == "__main__":
    main()
