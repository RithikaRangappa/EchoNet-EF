
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class EchoNetResNet18(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        # Load ResNet-18 with ImageNet pretrained weights
        weights = (
            ResNet18_Weights.DEFAULT if pretrained else None
        )

        self.model = resnet18(weights=weights)

        # Get the number of input features
        num_features = self.model.fc.in_features

        # Replace classification head with EF regression head
        self.model.fc = nn.Linear(num_features, 1)

    def forward(self, x):

        output = self.model(x)

        # Return one EF prediction per image
        return output.squeeze(1)
