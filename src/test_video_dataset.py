
import torch

from torch.utils.data import DataLoader
from src.video_dataset import EchoNetVideoDataset


CSV_FILE = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"


dataset = EchoNetVideoDataset(
    csv_file=CSV_FILE,
    video_dir=VIDEO_DIR,
    split="TRAIN",
    num_frames=16,
    image_size=112
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)

videos, ef = next(iter(loader))

print("\nVIDEO DATASET TEST")
print("-" * 40)

print("Batch shape:", videos.shape)
print("EF labels:", ef)
print("Data type:", videos.dtype)
print("All values finite:", torch.isfinite(videos).all().item())
print("Minimum pixel value:", videos.min().item())
print("Maximum pixel value:", videos.max().item())

assert videos.shape == (2, 3, 16, 112, 112)
assert ef.shape == (2,)
assert torch.isfinite(videos).all()

print("\nVideo dataset test passed!")
