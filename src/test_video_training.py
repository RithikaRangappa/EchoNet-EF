import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.video_dataset import EchoNetVideoDataset
from src.video_models import EchoNetR3D18

CSV_PATH = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

dataset = EchoNetVideoDataset(
    CSV_PATH,
    VIDEO_DIR,
    split="TRAIN",
    num_frames=16,
    image_size=112
)

loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

model = EchoNetR3D18(pretrained=True).to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

videos, targets = next(iter(loader))

videos = videos.to(device)
targets = targets.to(device)

optimizer.zero_grad()

predictions = model(videos)
loss = criterion(predictions, targets)

loss.backward()
optimizer.step()

print("Device:", device)
print("Video batch:", videos.shape)
print("Predictions:", predictions.detach())
print("Actual EF:", targets)
print("Training loss:", loss.item())
print("Forward and backward pass successful!")