
import cv2
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset


class EchoNetVideoDataset(Dataset):

    def __init__(
        self,
        csv_file,
        video_dir,
        split="TRAIN",
        num_frames=16,
        image_size=112
    ):

        self.df = pd.read_csv(csv_file)

        self.df = self.df[
            self.df["Split"] == split
        ].reset_index(drop=True)

        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.image_size = image_size

        # Kinetics-400 normalization
        self.mean = torch.tensor(
            [0.43216, 0.394666, 0.37645]
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.22803, 0.22145, 0.216989]
        ).view(1, 3, 1, 1)

        print(
            f"{split} video dataset loaded: "
            f"{len(self.df)} videos"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        video_path = (
            self.video_dir / (row["FileName"] + ".avi")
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
                f"Invalid video: {video_path}"
            )

        # Uniform temporal sampling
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
                    f"Could not decode frame {frame_index}"
                )

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (self.image_size, self.image_size)
            )

            frame = torch.from_numpy(
                frame.copy()
            ).permute(2, 0, 1).float() / 255.0

            frames.append(frame)

        cap.release()

        # [T, C, H, W]
        video = torch.stack(frames)

        # Normalize each frame
        video = (
            video - self.mean
        ) / self.std

        # R3D input: [C, T, H, W]
        video = video.permute(1, 0, 2, 3)

        ef = torch.tensor(
            float(row["EF"]),
            dtype=torch.float32
        )

        return video, ef
