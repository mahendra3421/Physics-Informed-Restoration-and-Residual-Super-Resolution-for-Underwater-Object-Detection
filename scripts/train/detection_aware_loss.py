import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class DetectionAwareLoss(nn.Module):
    """
    Truly differentiable Detection-Aware Loss using a frozen YOLOv8 PyTorch backbone/head.

    Unlike non-differentiable NumPy inference wrappers, this passes normalized [B, 3, H, W]
    tensors directly through `yolo_model.model` so gradients flow back into EnhancedDnCNN
    and SRHead:
      - When `clean_images_tensor` is provided: aligns YOLO's class probability maps and box
        regressions on the restored image to those of the clean reference (preventing hallucination).
      - When no clean target is provided: maximizes top-k object confidence scores directly.
    """
    def __init__(self, yolo_model, device="cpu", align_size=256, top_k=20):
        super().__init__()
        self.det_model = yolo_model.model.to(device).eval()
        for p in self.det_model.parameters():
            p.requires_grad = False
        self.align_size = align_size
        self.top_k = top_k

    def _prepare_input(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        h, w = x.shape[2], x.shape[3]
        target_h = max(((h + 31) // 32) * 32, self.align_size)
        target_w = max(((w + 31) // 32) * 32, self.align_size)
        if h != target_h or w != target_w:
            x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return x

    def forward(self, enhanced_images_tensor, clean_images_tensor=None):
        enh_in = self._prepare_input(enhanced_images_tensor)
        enh_preds = self.det_model(enh_in)
        enh_raw = enh_preds[0] if isinstance(enh_preds, (list, tuple)) else enh_preds
        enh_cls = enh_raw[:, 4:, :].contiguous()  # [B, num_classes, num_anchors]
        enh_box = enh_raw[:, :4, :].contiguous()

        if clean_images_tensor is not None:
            with torch.no_grad():
                clean_in = self._prepare_input(clean_images_tensor)
                clean_preds = self.det_model(clean_in)
                clean_raw = clean_preds[0] if isinstance(clean_preds, (list, tuple)) else clean_preds
                clean_cls = clean_raw[:, 4:, :].contiguous()
                clean_box = clean_raw[:, :4, :].contiguous()

            cls_loss = F.l1_loss(enh_cls, clean_cls)
            box_loss = F.smooth_l1_loss(enh_box, clean_box) * 0.05
            return cls_loss + box_loss

        max_cls_per_anchor = enh_cls.max(dim=1).values  # [B, num_anchors]
        k = min(self.top_k, max_cls_per_anchor.shape[1])
        topk_conf = max_cls_per_anchor.topk(k, dim=1).values.mean()
        return 1.0 - topk_conf


def detection_confidence_loss(yolo_model, enhanced_images_tensor, clean_images_tensor=None, device="cpu"):
    """
    Functional wrapper around DetectionAwareLoss for one-off training loops.
    Returns a scalar differentiable tensor connected to `enhanced_images_tensor`.
    """
    criterion = DetectionAwareLoss(yolo_model, device=device)
    return criterion(enhanced_images_tensor, clean_images_tensor=clean_images_tensor)
