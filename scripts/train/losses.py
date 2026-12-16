import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CharbonnierLoss(nn.Module):
    """
    Charbonnier Loss: Smooth L1 variant resistant to outliers.
    Loss = sqrt((pred - target)^2 + eps^2)
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class SobelEdgeLoss(nn.Module):
    """
    Gradient / Edge Loss using horizontal and vertical Sobel filters.
    Preserves crisp object contours and fine benthic boundaries.
    """
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0],
                           [0.0, 0.0, 0.0],
                           [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    def _gradients(self, x):
        gx = F.conv2d(x, self.kx.to(x.device), padding=1, groups=3)
        gy = F.conv2d(x, self.ky.to(x.device), padding=1, groups=3)
        return gx, gy

    def forward(self, pred, target):
        px, py = self._gradients(pred)
        tx, ty = self._gradients(target)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


class SSIMLoss(nn.Module):
    """
    Differentiable 1 - SSIM structural similarity loss over 11x11 Gaussian windows.
    """
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window_2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", window_2d.repeat(3, 1, 1, 1))

    def forward(self, pred, target):
        w = self.window.to(pred.device)
        pad = self.window_size // 2
        mu1 = F.conv2d(pred, w, padding=pad, groups=3)
        mu2 = F.conv2d(target, w, padding=pad, groups=3)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, w, padding=pad, groups=3) - mu1_sq
        sigma2_sq = F.conv2d(target * target, w, padding=pad, groups=3) - mu2_sq
        sigma12 = F.conv2d(pred * target, w, padding=pad, groups=3) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        )
        return torch.clamp(1.0 - ssim_map.mean(), 0.0, 2.0)


class PerceptualLoss(nn.Module):
    """
    Perceptual Loss using pretrained VGG16 feature representation.
    """
    def __init__(self, device="cpu"):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[:16].to(device)
            self.vgg = vgg.eval()
            for p in self.vgg.parameters():
                p.requires_grad = False
            self.available = True
        except Exception as e:
            print(f"[warning] Could not load VGG16 perceptual loss: {e}")
            self.available = False

    def forward(self, pred, target):
        if not self.available:
            return torch.tensor(0.0, device=pred.device)
        return F.l1_loss(self.vgg(pred), self.vgg(target))


class ColorConsistencyLoss(nn.Module):
    """
    Color Consistency Loss: Penalizes shifts in spatial channel mean (R, G, B).
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_mean = pred.mean(dim=[2, 3])
        target_mean = target.mean(dim=[2, 3])
        return F.l1_loss(pred_mean, target_mean)


class CombinedLoss(nn.Module):
    """
    Combined Loss for Underwater Image Restoration:
    Total = w_char * Charbonnier + w_ssim * SSIM + w_edge * SobelEdge
          + w_perceptual * Perceptual + w_color * ColorConsistency
    """
    def __init__(
        self,
        w_char=1.0,
        w_perceptual=0.05,
        w_color=0.1,
        w_ssim=0.15,
        w_edge=0.1,
        device="cpu",
    ):
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.ssim = SSIMLoss().to(device) if w_ssim > 0 else None
        self.edge = SobelEdgeLoss().to(device) if w_edge > 0 else None
        self.perceptual = PerceptualLoss(device=device) if w_perceptual > 0 else None
        self.color_consistency = ColorConsistencyLoss()
        self.w_char = w_char
        self.w_perceptual = w_perceptual
        self.w_color = w_color
        self.w_ssim = w_ssim
        self.w_edge = w_edge

    def forward(self, pred, target):
        l_char = self.charbonnier(pred, target)
        l_color = self.color_consistency(pred, target)
        l_ssim = self.ssim(pred, target) if self.ssim is not None else torch.tensor(0.0, device=pred.device)
        l_edge = self.edge(pred, target) if self.edge is not None else torch.tensor(0.0, device=pred.device)

        if self.perceptual is not None and self.w_perceptual > 0:
            l_perceptual = self.perceptual(pred, target)
        else:
            l_perceptual = torch.tensor(0.0, device=pred.device)

        total_loss = (
            (self.w_char * l_char)
            + (self.w_ssim * l_ssim)
            + (self.w_edge * l_edge)
            + (self.w_perceptual * l_perceptual)
            + (self.w_color * l_color)
        )

        metrics = {
            "total": total_loss.item(),
            "charbonnier": l_char.item(),
            "ssim": l_ssim.item(),
            "edge": l_edge.item(),
            "perceptual": l_perceptual.item() if isinstance(l_perceptual, torch.Tensor) else 0.0,
            "color": l_color.item(),
        }
        return total_loss, metrics
