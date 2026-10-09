import torch
import torch.nn as nn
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
        return nn.functional.l1_loss(self.vgg(pred), self.vgg(target))

class ColorConsistencyLoss(nn.Module):
    """
    Color Consistency Loss: Penalizes shifts in spatial channel mean (R, G, B).
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_mean = pred.mean(dim=[2, 3])
        target_mean = target.mean(dim=[2, 3])
        return nn.functional.l1_loss(pred_mean, target_mean)

class CombinedLoss(nn.Module):
    """
    Combined Loss for Underwater Image Restoration:
    Total = w_char * Charbonnier + w_perceptual * Perceptual + w_color * ColorConsistency
    """
    def __init__(self, w_char=1.0, w_perceptual=0.1, w_color=0.1, device="cpu"):
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.perceptual = PerceptualLoss(device=device) if w_perceptual > 0 else None
        self.color_consistency = ColorConsistencyLoss()
        self.w_char = w_char
        self.w_perceptual = w_perceptual
        self.w_color = w_color

    def forward(self, pred, target):
        l_char = self.charbonnier(pred, target)
        l_color = self.color_consistency(pred, target)
        
        if self.perceptual is not None and self.w_perceptual > 0:
            l_perceptual = self.perceptual(pred, target)
        else:
            l_perceptual = torch.tensor(0.0, device=pred.device)
            
        total_loss = (self.w_char * l_char) + (self.w_perceptual * l_perceptual) + (self.w_color * l_color)
        
        metrics = {
            "total": total_loss.item(),
            "charbonnier": l_char.item(),
            "perceptual": l_perceptual.item() if isinstance(l_perceptual, torch.Tensor) else 0.0,
            "color": l_color.item()
        }
        return total_loss, metrics
