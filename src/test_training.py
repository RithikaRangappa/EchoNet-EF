
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import EchoNetDataset
from src.models import EchoNetResNet18

CSV_PATH = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

dataset = EchoNetDataset(
    CSV_PATH, VIDEO_DIR, split="TRAIN", num_frames=1
)

loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

model = EchoNetResNet18(pretrained=True).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.L1Loss()

images, ef = next(iter(loader))

images = images.to(device)
ef = ef.to(device)

model.train()
optimizer.zero_grad()

predictions = model(images)
loss = criterion(predictions, ef)

loss.backward()
optimizer.step()

print("Device:", device)
print("Batch shape:", images.shape)
print("Predictions:", predictions.detach().cpu())
print("Actual EF:", ef.cpu())
print("Training loss:", loss.item())
print("One training step completed successfully!")
