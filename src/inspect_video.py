
import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

video_path = Path(
    "/Users/rithika/echo-data/Videos/0X5DD5283AC43CCDD1.avi"
)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open video!")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Select 8 evenly spaced frames
frame_indices = np.linspace(
    0, total_frames - 1, 8, dtype=int
)

frames = []

for index in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    success, frame = cap.read()

    if success:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append((index, frame))

cap.release()

# Display frames in a 2 x 4 grid
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

for ax, (index, frame) in zip(axes.flat, frames):
    ax.imshow(frame)
    ax.set_title(f"Frame {index}")
    ax.axis("off")

plt.suptitle("Echocardiogram: Frames Across the Cardiac Cycle")
plt.tight_layout()
plt.show()

print("Total video frames:", total_frames)
print("Frames successfully extracted:", len(frames))
print("Selected frame indices:", frame_indices)
