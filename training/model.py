import torch
from torch import nn


class ParkingCNN(nn.Module):
    """Small two-class CNN for 64x64 RGB parking-space crops."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def save_model(model, path, optimizer=None, epoch=None, validation_accuracy=None):
    path = str(path)
    checkpoint = {
        "model_state": model.state_dict(),
        "architecture": "ParkingCNN",
        "input_size": [64, 64],
        "classes": [0, 1],
        "epoch": epoch,
        "validation_accuracy": validation_accuracy,
    }
    if optimizer is not None:
        checkpoint["optimizer_state"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    model = ParkingCNN()
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model
