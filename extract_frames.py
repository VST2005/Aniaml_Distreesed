import os
import cv2


def extract_frames_from_video(video_path, output_folder, fps_skip=5):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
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
    print(f"Extracted {saved} frames from {video_path} to {output_folder}")


def process_all_videos(raw_root, output_root, set_name="train"):
    for cls_name in ["normal", "distress"]:
        class_input_dir = os.path.join(raw_root, cls_name)
        if not os.path.isdir(class_input_dir):
            continue

        class_output_dir = os.path.join(output_root, set_name, cls_name)
        os.makedirs(class_output_dir, exist_ok=True)

        for vid_file in os.listdir(class_input_dir):
            if not vid_file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                continue

            video_path = os.path.join(class_input_dir, vid_file)
            vid_name = os.path.splitext(vid_file)[0]
            output_folder = os.path.join(class_output_dir, vid_name)
            extract_frames_from_video(video_path, output_folder)


if __name__ == "__main__":
    raw_root = "data/raw_videos"
    output_root = "data"
    process_all_videos(raw_root, output_root, set_name="train")
