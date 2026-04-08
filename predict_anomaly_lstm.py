import os
import cv2
import numpy as np
import torch
from torchvision import transforms
import joblib

from models.resnet_lstm_feature import ResNetLSTMFeatureExtractor
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_BUNDLE_PATH = os.path.join(PROJECT_ROOT, "anomaly_lstm_ocsvm.pkl")
FEATURE_EXTRACTOR_WEIGHTS = os.path.join(PROJECT_ROOT, "resnet_lstm_feature.pth")

FPS_SKIP = 5
MAX_FRAMES = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_video_frames(video_path, fps_skip=5, max_frames=64):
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

    if not frames:
        raise RuntimeError(f"No frames extracted from {video_path}")

    return frames


def load_models():
    if not os.path.isfile(MODEL_BUNDLE_PATH):
        raise FileNotFoundError(f"Model bundle not found: {MODEL_BUNDLE_PATH}")
    if not os.path.isfile(FEATURE_EXTRACTOR_WEIGHTS):
        raise FileNotFoundError(f"Feature extractor weights not found: {FEATURE_EXTRACTOR_WEIGHTS}")

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    scaler = bundle["scaler"]
    ocsvm = bundle["ocsvm"]
    hidden_size = bundle.get("hidden_size", 256)

    feature_extractor = ResNetLSTMFeatureExtractor(
        hidden_size=hidden_size,
        num_layers=1,
        train_cnn=False
    )
    state_dict = torch.load(FEATURE_EXTRACTOR_WEIGHTS, map_location=DEVICE)
    feature_extractor.load_state_dict(state_dict)
    feature_extractor.to(DEVICE)
    feature_extractor.eval()

    return feature_extractor, scaler, ocsvm


def predict_video(video_path):
    print(f"🎥 Analyzing video: {video_path}")

    feature_extractor, scaler, ocsvm = load_models()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    raw_frames = extract_video_frames(
        video_path,
        fps_skip=FPS_SKIP,
        max_frames=MAX_FRAMES
    )
    frame_tensors = [transform(f) for f in raw_frames]
    frames_tensor = torch.stack(frame_tensors, dim=0)  

    
    feat = feature_extractor.extract_feature(frames_tensor, device=DEVICE)  
    X = feat.reshape(1, -1)
    X_scaled = scaler.transform(X)

    y = ocsvm.predict(X_scaled)[0]                
    score = ocsvm.decision_function(X_scaled)[0]  

    if y == 1:
        label = "normal"
    else:
        label = "distress / abnormal"

    print(f"✅ Prediction: {label.upper()}")
    print(f"   Anomaly score: {score:.4f}")
    return label, score


if __name__ == "__main__":
    
    test_video = os.path.join(PROJECT_ROOT, "data", "raw_videos_all", "1.mp4")
    predict_video(test_video)
