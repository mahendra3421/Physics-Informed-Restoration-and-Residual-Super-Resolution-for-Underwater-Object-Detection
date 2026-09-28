import torch
import torch.nn as nn

class DnCNN(nn.Module):
    """
    Vanilla DnCNN baseline architecture as described in the base paper.
    Flat CNN with residual learning (predicts residual noise).
    """
    def __init__(self, channels=3, num_layers=17, features=64):
        super().__init__()
        layers = [
            nn.Conv2d(channels, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        ]
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Conv2d(features, features, kernel_size=3, padding=1),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True)
            ])
        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.body(x)
        return x - noise  # Residual learning: clean = input - noise
