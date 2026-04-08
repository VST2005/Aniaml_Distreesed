import os
import csv

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")
CSV_OUT = os.path.join(PROJECT_ROOT, "data", "labels.csv")


def main():
    print(f"📁 SOURCE_DIR: {SOURCE_DIR}")
    if not os.path.isdir(SOURCE_DIR):
        raise RuntimeError(f"SOURCE_DIR does not exist: {SOURCE_DIR}")

    video_files = [
        f for f in os.listdir(SOURCE_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if not video_files:
        raise RuntimeError(f"No video files found in {SOURCE_DIR}")

    # Sort safely (numeric if pure digits, otherwise as string)
    def sort_key(name):
        base = os.path.splitext(name)[0]
        return int(base) if base.isdigit() else base

    video_files = sorted(video_files, key=sort_key)

    os.makedirs(os.path.dirname(CSV_OUT), exist_ok=True)

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for vf in video_files:
            writer.writerow([vf, ""])

    print(f"✅ labels.csv created at: {CSV_OUT}")
    print("   Open it and fill the 'label' column with 'normal' or 'distress'.")


if __name__ == "__main__":
    main()
