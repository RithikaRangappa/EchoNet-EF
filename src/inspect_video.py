"""Display sampled frames from a local echocardiography video for inspection.

Usage:
    python -m src.inspect_video /path/to/video.avi

This utility does not save frames or videos.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", type=Path)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0, total_frames - 1, min(8, total_frames), dtype=int
    )

    frames = []
    for index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append((index, frame))

    cap.release()

    if not frames:
        raise RuntimeError("No frames could be decoded.")

    columns = min(4, len(frames))
    rows = int(np.ceil(len(frames) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (index, frame) in zip(axes, frames):
        ax.imshow(frame)
        ax.set_title(f"Frame {index}")
        ax.axis("off")

    for ax in axes[len(frames):]:
        ax.axis("off")

    plt.suptitle("Sampled echocardiography video frames")
    plt.tight_layout()
    plt.show()

    print("Total video frames:", total_frames)
    print("Frames displayed:", len(frames))
    print("Selected frame indices:", frame_indices)


if __name__ == "__main__":
    main()
