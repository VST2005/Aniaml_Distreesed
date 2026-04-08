import os
import cv2
import random

# ==== CONFIG ====

# Project root (auto-detected)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Folder where ALL your .mp4 videos are kept
SOURCE_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos_all")

# Output root where train/val/test will be created
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "data")

# Train / Val / Test split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# How often to save a frame (every N-th frame)
FPS_SKIP = 5   # increase to 10 for fewer frames

# Keywords used to detect labels from filenames
NORMAL_KEYWORDS = ["normal", "healthy"]
DISTRESS_KEYWORDS = ["distress", "sick", "ill", "abnormal"]


# ==== FUNCTIONS ====

def get_label_from_filename(filename: str):
    name_lower = filename.lower()
    for k in NORMAL_KEYWORDS:
        if k in name_lower:
            return "normal"
    for k in DISTRESS_KEYWORDS:
        if k in name_lower:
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
        # Save every fps_skip-th frame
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
    if not os.path.isdir(SOURCE_DIR):
        raise RuntimeError(f"SOURCE_DIR does not exist: {SOURCE_DIR}")

    all_videos = [
        f for f in os.listdir(SOURCE_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if not all_videos:
        raise RuntimeError(f"No video files found in {SOURCE_DIR}")

    # Collect videos by label
    videos_by_label = {"normal": [], "distress": []}

    for fname in all_videos:
        label = get_label_from_filename(fname)
        if label is None:
            print(f"⚠️ Skipping (no label keyword found): {fname}")
            continue
        videos_by_label[label].append(fname)

    print("✅ Videos found by label:")
    print(f"  normal   : {len(videos_by_label['normal'])}")
    print(f"  distress : {len(videos_by_label['distress'])}")

    # Split each label into train/val/test
    for label, video_list in videos_by_label.items():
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
            "test": video_list[n_train + n_val:]
        }

        for split_name, vids in splits.items():
            print(f"\n📂 Processing {label} - {split_name} ({len(vids)} videos)")
            for vid_name in vids:
                src_path = os.path.join(SOURCE_DIR, vid_name)
                # remove extension to use as folder name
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
