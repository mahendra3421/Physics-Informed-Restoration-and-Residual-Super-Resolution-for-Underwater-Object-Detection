import torch
import torch.nn as nn
import torch.nn.functional as F

class SRHead(nn.Module):
    """
    Residual PixelShuffle Super-Resolution Head:
    Refines restoration feature maps, expands channels (C * r^2), and performs
    sub-pixel convolution for 2x spatial upscaling.
    
    Includes global bilinear residual skip connection to ensure baseline stability,
    prevent artifact collapse, and accelerate high-frequency detail recovery.
    """
    def __init__(self, channels=3, upscale_factor=2, features=64):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.channels = channels
        
        self.refine = nn.Sequential(
            nn.Conv2d(channels, features, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.expand = nn.Conv2d(features, channels * (upscale_factor ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.final_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        
        # Zero-initialize the final convolution so initial output is clean bilinear upsampling
        # and residual high-frequencies are learned progressively
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, x):
        # Global bilinear skip connection
        base_upscaled = F.interpolate(x, scale_factor=self.upscale_factor, mode='bilinear', align_corners=False)
        
        # Residual high-frequency estimation
        feat = self.refine(x)
        feat = self.expand(feat)
        shuffled = self.pixel_shuffle(feat)  # [B, channels, H * r, W * r]
        residual = self.final_conv(shuffled)
        
        return torch.clamp(base_upscaled + residual, 0.0, 1.0)

class EnhancedDnCNN_SR(nn.Module):
    """
    Integrated Pipeline: 4-Channel Enhanced DnCNN + 2x Residual PixelShuffle SR Head.
    """
    def __init__(self, enhanced_model, sr_head):
        super().__init__()
        self.enhanced = enhanced_model
        self.sr = sr_head

    def forward(self, x_4ch, return_sr_only=False):
        # x_4ch is [B, 4, H, W]
        restored_rgb = self.enhanced(x_4ch)  # [B, 3, H, W]
        upscaled_rgb = self.sr(restored_rgb)  # [B, 3, H*2, W*2]
        if return_sr_only:
            return upscaled_rgb
        return restored_rgb, upscaled_rgb
