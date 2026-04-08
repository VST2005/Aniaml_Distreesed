import os
import csv
import cv2
import random

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

SOURCE_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "labels.csv")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "data")

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

FPS_SKIP = 5  # save every 5th frame


def normalize_label(label_raw: str):
    if label_raw is None:
        return None
    label = label_raw.strip().lower()
    if label in ["0", "normal", "healthy"]:
        return "normal"
    if label in ["1", "distress", "sick", "ill", "abnormal"]:
        return "distress"
    return None


def extract_frames_from_video(video_path, output_folder, fps_skip=5):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return 0

    success, frame = cap.read()
    count = 0
    saved = 0

    while success:
        if count % fps_skip == 0:
            frame_name = os.path.join(output_folder, f"frame_{saved:04d}.jpg")
            cv2.imwrite(frame_name, frame)
            saved += 1

        success, frame = cap.read()
        count += 1

    cap.release()
    print(f"🎞 Extracted {saved} frames from {os.path.basename(video_path)} → {output_folder}")
    return saved


def main():
    print(f"📁 SOURCE_DIR: {SOURCE_DIR}")
    print(f"📄 CSV_PATH  : {CSV_PATH}")

    if not os.path.isdir(SOURCE_DIR):
        raise RuntimeError(f"SOURCE_DIR does not exist: {SOURCE_DIR}")
    if not os.path.isfile(CSV_PATH):
        raise RuntimeError(f"CSV file not found: {CSV_PATH}")

    samples = {"normal": [], "distress": []}

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "filename" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise RuntimeError(f"CSV must have columns: filename,label. Found: {reader.fieldnames}")

        for row in reader:
            fname = row["filename"]
            label_raw = row["label"]

            label = normalize_label(label_raw)
            if label is None:
                print(f"⚠️ Skipping {fname}: invalid/empty label '{label_raw}'")
                continue

            video_path = os.path.join(SOURCE_DIR, fname)
            if not os.path.isfile(video_path):
                print(f"⚠️ Listed in CSV but not found: {video_path}")
                continue

            samples[label].append(fname)

    print("✅ Labeled videos count:")
    print(f"  normal   : {len(samples['normal'])}")
    print(f"  distress : {len(samples['distress'])}")

    for label, video_list in samples.items():
        if not video_list:
            print(f"⚠️ No videos for label: {label}, skipping...")
            continue

        random.shuffle(video_list)
        total = len(video_list)

        n_train = int(total * TRAIN_RATIO)
        n_val = int(total * VAL_RATIO)
        n_test = total - n_train - n_val

        splits = {
            "train": video_list[:n_train],
            "val": video_list[n_train:n_train + n_val],
            "test": video_list[n_train + n_val:],
        }

        for split_name, vids in splits.items():
            print(f"\n📂 Processing {label} - {split_name} ({len(vids)} videos)")
            for vid_name in vids:
                src_path = os.path.join(SOURCE_DIR, vid_name)
                base_name = os.path.splitext(vid_name)[0]

                out_dir = os.path.join(OUTPUT_ROOT, split_name, label, base_name)
                num_frames = extract_frames_from_video(src_path, out_dir, fps_skip=FPS_SKIP)

                if num_frames == 0:
                    print(f"⚠️ No frames extracted for {vid_name}, check the file.")

    print("\n✅ DONE. Check folders:")
    print(f"  {os.path.join(OUTPUT_ROOT, 'train')}")
    print(f"  {os.path.join(OUTPUT_ROOT, 'val')}")
    print(f"  {os.path.join(OUTPUT_ROOT, 'test')}")


if __name__ == "__main__":
    main()
