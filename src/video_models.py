
import torch
import torch.nn as nn

from torchvision.models.video import (
    r3d_18,
    R3D_18_Weights
)


class EchoNetR3D18(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            R3D_18_Weights.KINETICS400_V1
            if pretrained else None
        )

        self.model = r3d_18(weights=weights)

        num_features = self.model.fc.in_features

        # Replace 400-class action recognition head
        # with a single EF regression output.
        self.model.fc = nn.Linear(num_features, 1)

    def forward(self, x):

        output = self.model(x)

        return output.squeeze(1)


if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = EchoNetR3D18(pretrained=True).to(device)

    dummy_input = torch.randn(
        2, 3, 16, 112, 112
    ).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print("Device:", device)
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Predictions:", output)
    print("R3D-18 model loaded successfully!")
