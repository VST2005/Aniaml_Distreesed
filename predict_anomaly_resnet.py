import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import joblib

# ------------ CONFIG ------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_BUNDLE_PATH = os.path.join(PROJECT_ROOT, "anomaly_resnet_ocsvm.pkl")
FPS_SKIP = 5
MAX_FRAMES = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -------------------------------


def get_resnet_feature_extractor():
    base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    modules = list(base_model.children())[:-1]  # drop final fc
    feature_extractor = nn.Sequential(*modules)
    feature_extractor.to(DEVICE)
    feature_extractor.eval()
    return feature_extractor


def extract_video_feature(video_path, feature_extractor, transform,
                          fps_skip=5, max_frames=64):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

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
        raise RuntimeError(f"No frames extracted from {video_path}")

    frame_tensors = [transform(f) for f in frames]
    batch = torch.stack(frame_tensors, dim=0).to(DEVICE)  # (T, C, H, W)

    with torch.no_grad():
        feats = feature_extractor(batch)        # (T, 512, 1, 1)
        feats = feats.view(feats.size(0), -1)   # (T, 512)

    vid_feat = feats.mean(dim=0).cpu().numpy()  # (512,)
    return vid_feat


def predict_video(video_path):
    if not os.path.isfile(MODEL_BUNDLE_PATH):
        raise FileNotFoundError(f"Model bundle not found: {MODEL_BUNDLE_PATH}")

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    scaler = bundle["scaler"]
    ocsvm = bundle["ocsvm"]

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

    print(f"🎥 Analyzing video: {video_path}")
    feat = extract_video_feature(
        video_path,
        feature_extractor,
        transform,
        fps_skip=FPS_SKIP,
        max_frames=MAX_FRAMES,
    )

    X = feat.reshape(1, -1)
    X_scaled = scaler.transform(X)

    y = ocsvm.predict(X_scaled)[0]                # 1 = normal, -1 = anomaly
    score = ocsvm.decision_function(X_scaled)[0]  # higher = more normal

    if y == 1:
        label = "normal"
    else:
        label = "distress / abnormal"

    print(f"✅ Prediction: {label.upper()}")
    print(f"   Anomaly score: {score:.4f}")
    return label, score


if __name__ == "__main__":
    # Change this to any video you want to test
    test_video = os.path.join(PROJECT_ROOT, "data", "raw_videos_all", "1.mp4")
    predict_video(test_video)
