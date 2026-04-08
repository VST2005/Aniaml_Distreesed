import os
from glob import glob
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class VideoFolderDataset(Dataset):
    """
    Expects folder structure:
    root/
        normal/vid1/frame_XXXX.jpg
        normal/vid2/frame_XXXX.jpg
        distress/vid3/frame_XXXX.jpg
    """

    def __init__(self, root_dir, sequence_length=16, transform=None):
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.transform = transform

        self.samples = []  # list of (frames_folder_path, label)

        classes = ["normal", "distress"]
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

        for cls_name in classes:
            class_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(class_dir):
                continue

            for vid_dir in os.listdir(class_dir):
                vid_path = os.path.join(class_dir, vid_dir)
                if not os.path.isdir(vid_path):
                    continue
                label = self.class_to_idx[cls_name]
                self.samples.append((vid_path, label))

    def __len__(self):
        return len(self.samples)

    def _load_frames(self, vid_path):
        frame_paths = sorted(glob(os.path.join(vid_path, '*.jpg')))
        if len(frame_paths) == 0:
            raise RuntimeError(f"No frames in {vid_path}")

        if len(frame_paths) < self.sequence_length:
            repeat = (self.sequence_length + len(frame_paths) - 1) // len(frame_paths)
            frame_paths = (frame_paths * repeat)[:self.sequence_length]
        else:
            frame_paths = frame_paths[:self.sequence_length]

        frames = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            if self.transform:
                img = self.transform(img)
            frames.append(img)

        frames_tensor = torch.stack(frames, dim=0)  # (T, C, H, W)
        return frames_tensor

    def __getitem__(self, idx):
        vid_path, label = self.samples[idx]
        frames_tensor = self._load_frames(vid_path)
        label = torch.tensor(label, dtype=torch.long)
        return frames_tensor, label
