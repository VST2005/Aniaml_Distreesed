import os
import tempfile
import streamlit as st

from predict_anomaly_lstm import predict_video, PROJECT_ROOT


st.set_page_config(page_title="Animal Distress Detection (LSTM Anomaly)", layout="centered")

st.title(" AI-Based Animal Distress Detection (ResNet + LSTM + Anomaly)")
st.write(
    "Upload an animal behavior video. The system uses deep features from ResNet18, "
    "temporal modeling with LSTM, and One-Class SVM anomaly detection to classify behavior "
    "as normal or distress/abnormal."
)

uploaded_file = st.file_uploader(
    "Upload a video file (.mp4, .avi, .mov, .mkv)",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    # Save uploaded video to temp file
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=os.path.splitext(uploaded_file.name)[1]
    ) as tmp:
        tmp.write(uploaded_file.read())
        temp_video_path = tmp.name

    st.video(temp_video_path)

    if st.button("Analyze Video"):
        with st.spinner("Analyzing with ResNet + LSTM + One-Class SVM..."):
            label, score = predict_video(temp_video_path)

        if "distress" in label.lower():
            st.error(f"Prediction: {label.upper()} (anomaly score: {score:.4f})")
            st.write(
                "⚠️ This clip appears **abnormal/distress-like** compared to learned normal behavior."
            )
        else:
            st.success(f"Prediction: {label.upper()} (anomaly score: {score:.4f})")
            st.write(
                "✅ This clip appears consistent with **normal behavior** observed during training."
            )

        st.caption(
            "Note: A lower or negative anomaly score indicates more abnormal behavior."
        )
