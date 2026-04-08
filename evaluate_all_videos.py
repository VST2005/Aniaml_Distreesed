import os
from predict_anomaly_resnet import predict_video, PROJECT_ROOT

import csv


def main():
    video_dir = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")
    out_csv = os.path.join(PROJECT_ROOT, "results_anomaly_all_videos.csv")

    if not os.path.isdir(video_dir):
        raise RuntimeError(f"Video folder not found: {video_dir}")

    video_files = [
        f for f in os.listdir(video_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]
    video_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    if not video_files:
        raise RuntimeError(f"No video files found in {video_dir}")

    rows = []
    for vf in video_files:
        path = os.path.join(video_dir, vf)
        print("\n==============================")
        print(f"Processing {vf}")
        label, score = predict_video(path)
        rows.append({
            "filename": vf,
            "predicted_label": label,
            "anomaly_score": score
        })

    # save to CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "predicted_label", "anomaly_score"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n✅ Saved results to:", out_csv)


if __name__ == "__main__":
    main()
