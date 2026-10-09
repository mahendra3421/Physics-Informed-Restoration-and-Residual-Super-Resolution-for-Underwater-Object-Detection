import torch
import torch.nn as nn
from .blocks import ResidualDenseBlock
from .cbam import CBAM

class EnhancedBlock(nn.Module):
    """
    Enhanced Residual Dense Block with CBAM Attention and Global Block Residual.
    """
    def __init__(self, channels=64, growth=32):
        super().__init__()
        self.rdb = ResidualDenseBlock(channels, growth=growth)
        self.cbam = CBAM(channels)

    def forward(self, x):
        residual = x
        out = self.rdb(x)
        out = self.cbam(out)
        return residual + out  # Global block residual

class EnhancedDnCNN(nn.Module):
    """
    Enhanced DnCNN Architecture:
    - Accepts 4-channel input [R, G, B, T] (RGB + UDCP Transmission Map T)
    - Stack of Enhanced RDB + CBAM Blocks
    - Residual Learning: Clean Image = Degraded RGB - Predicted Noise
    """
    def __init__(self, in_channels=4, out_channels=3, features=64, num_blocks=4):
        super().__init__()
        self.entry = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[EnhancedBlock(features) for _ in range(num_blocks)])
        self.exit = nn.Conv2d(features, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        # x is 4-channel [B, 4, H, W] where x[:, :3] is RGB degraded and x[:, 3:4] is UDCP map T
        rgb_input = x[:, :3, :, :]
        feat = self.entry(x)
        feat = self.blocks(feat)
        noise = self.exit(feat)
        return rgb_input - noise  # Residual restoration
