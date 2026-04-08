# predict_anomaly.py
import os
import cv2
import torch
import numpy as np
from torchvision import transforms

from models.video_cnn_lstm import CNNLSTMVideoClassifier

import joblib


SEQUENCE_LENGTH = 16
FPS_SKIP = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "best_model.pth"
OCSVM_PATH = "anomaly_ocsvm.pkl"


def extract_frames_for_inference(video_path, sequence_length=16, fps_skip=5):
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
        count += 1

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")

    if len(frames) < sequence_length:
        repeat = (sequence_length + len(frames) - 1) // len(frames)
        frames = (frames * repeat)[:sequence_length]
    else:
        frames = frames[:sequence_length]

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    frame_tensors = [transform(f) for f in frames]
    frames_tensor = torch.stack(frame_tensors, dim=0)  # (T, C, H, W)
    return frames_tensor


def load_feature_model():
    model = CNNLSTMVideoClassifier(
        hidden_size=256,
        num_layers=1,
        num_classes=2,
        train_cnn=False
    )
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def load_ocsvm():
    if not os.path.isfile(OCSVM_PATH):
        raise FileNotFoundError(f"OCSVM model not found: {OCSVM_PATH}")
    ocsvm = joblib.load(OCSVM_PATH)
    return ocsvm


def predict_video_anomaly(video_path):
    print(f"🎥 Video: {video_path}")
    frames_tensor = extract_frames_for_inference(
        video_path,
        sequence_length=SEQUENCE_LENGTH,
        fps_skip=FPS_SKIP
    )  # (T, C, H, W)

    frames_tensor = frames_tensor.unsqueeze(0)  # (1, T, C, H, W)

    model = load_feature_model()
    ocsvm = load_ocsvm()

    with torch.no_grad():
        feats = model.extract_features(frames_tensor, device=DEVICE)  # (1, hidden_size)
    feat_np = feats.numpy()  # (1, hidden_size)

    y = ocsvm.predict(feat_np)[0]                 # 1 = inlier(normal), -1 = outlier(anomaly)
    score = ocsvm.decision_function(feat_np)[0]   # higher -> more normal; lower -> more anomalous

    if y == 1:
        label = "normal"
    else:
        label = "distress / abnormal"

    print(f"✅ Anomaly decision: {label.upper()}")
    print(f"   Anomaly score (decision_function): {score:.4f}")
    return label, score


if __name__ == "__main__":
    # Example usage
    test_video = r"data\raw_videos_all\1.mp4"  # change this to a test video
    predict_video_anomaly(test_video)
