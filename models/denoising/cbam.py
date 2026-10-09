import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    """
    Channel Attention Module: Exploits inter-channel relationship of features.
    Combines AdaptiveAvgPool2d and AdaptiveMaxPool2d passed through a shared MLP.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        reduced_channels = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        weights = self.sigmoid(avg_out + max_out)
        return x * weights

class SpatialAttention(nn.Module):
    """
    Spatial Attention Module: Exploits inter-spatial relationship of features.
    Computes mean and max along channels, followed by 7x7 Convolution.
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        weights = self.sigmoid(self.conv(spatial))
        return x * weights

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM):
    Sequentially applies Channel Attention followed by Spatial Attention.
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction=reduction)
        self.spatial_att = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x
