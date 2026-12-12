
import cv2
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class EchoNetDataset(Dataset):

    def __init__(
        self,
        csv_file,
        video_dir,
        split="TRAIN",
        num_frames=1,
        image_size=224
    ):

        self.df = pd.read_csv(csv_file)

        # Keep only the requested dataset split
        self.df = self.df[
            self.df["Split"] == split
        ].reset_index(drop=True)

        self.video_dir = Path(video_dir)
        self.num_frames = num_frames

        # ImageNet preprocessing for pretrained ResNet
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print(f"{split} dataset loaded: {len(self.df)} videos")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        video_path = self.video_dir / (
            row["FileName"] + ".avi"
        )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            cap.release()
            raise RuntimeError(
                f"Video contains no frames: {video_path}"
            )

        # One frame: use the middle frame.
        # Multiple frames: sample uniformly across the video.
        if self.num_frames == 1:
            frame_indices = [total_frames // 2]
        else:
            frame_indices = np.linspace(
                0,
                total_frames - 1,
                self.num_frames,
                dtype=int
            )

        frames = []

        for frame_index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = cap.read()

            if not success:
                cap.release()
                raise RuntimeError(
                    f"Could not decode frame {frame_index} "
                    f"from {video_path}"
                )

            # Convert BGR to RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(frame)

            image_tensor = self.transform(image)

            frames.append(image_tensor)

        cap.release()

        # Shape: [C, H, W] for one frame
        # Shape: [T, C, H, W] for multiple frames
        if self.num_frames == 1:
            video_tensor = frames[0]
        else:
            video_tensor = torch.stack(frames)

        ef = torch.tensor(
            float(row["EF"]),
            dtype=torch.float32
        )

        return video_tensor, ef
