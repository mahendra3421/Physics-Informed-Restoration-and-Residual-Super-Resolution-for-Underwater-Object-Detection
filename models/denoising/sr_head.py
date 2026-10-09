import torch
import torch.nn as nn

class SRHead(nn.Module):
    """
    PixelShuffle Super-Resolution Head:
    Refines restoration feature maps, expands channels (C * r^2), and performs
    sub-pixel convolution for 2x spatial upscaling.
    """
    def __init__(self, channels=3, upscale_factor=2, features=64):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.expand = nn.Conv2d(features, channels * (upscale_factor ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.final_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        feat = self.refine(x)
        feat = self.expand(feat)
        upscaled = self.pixel_shuffle(feat)  # [B, channels, H * r, W * r]
        return self.final_conv(upscaled)

class EnhancedDnCNN_SR(nn.Module):
    """
    Integrated Pipeline: 4-Channel Enhanced DnCNN + 2x PixelShuffle SR Head.
    """
    def __init__(self, enhanced_model, sr_head):
        super().__init__()
        self.enhanced = enhanced_model
        self.sr = sr_head

    def forward(self, x_4ch):
        # x_4ch is [B, 4, H, W]
        restored_rgb = self.enhanced(x_4ch)  # [B, 3, H, W]
        upscaled_rgb = self.sr(restored_rgb)  # [B, 3, H*2, W*2]
        return restored_rgb, upscaled_rgb
