import torch.nn as nn
from torchvision import models


def create_model():
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(512, 10)

    return model
