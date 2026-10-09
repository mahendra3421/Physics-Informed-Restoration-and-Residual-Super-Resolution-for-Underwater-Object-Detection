import torch
import torch.nn as nn

class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block (RDB) for dense feature extraction & feature reuse.
    Consists of densely-connected conv layers with a local residual connection.
    """
    def __init__(self, channels=64, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels + growth, growth, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(channels + 2 * growth, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        c1 = self.relu(self.conv1(x))
        c2 = self.relu(self.conv2(torch.cat([x, c1], dim=1)))
        c3 = self.conv3(torch.cat([x, c1, c2], dim=1))
        return x + c3  # Local residual connection
