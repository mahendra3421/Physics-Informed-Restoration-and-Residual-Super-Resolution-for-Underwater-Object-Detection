import os
import sys
import torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def detection_confidence_loss(yolo_model, enhanced_images_tensor, device="cpu"):
    """
    Runs a frozen YOLO forward pass on enhanced images and returns a loss
    that is LOW when object detection confidence is HIGH.
    Loss = 1.0 - mean_detection_confidence.
    """
    yolo_model.eval()
    confidences = []
    
    # Convert PyTorch float tensor [B, 3, H, W] in [0, 1] to numpy list for YOLO
    images_np = (enhanced_images_tensor.clamp(0, 1).detach().cpu().numpy().transpose(0, 2, 3, 1) * 255).astype("uint8")
    
    with torch.no_grad():
        results = yolo_model.predict(images_np, device=device, verbose=False)
        
    for r in results:
        if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
            conf = r.boxes.conf
            if len(conf) > 0:
                confidences.append(conf.mean().item())
            else:
                confidences.append(0.0)
        else:
            confidences.append(0.0)
            
    if len(confidences) == 0:
        mean_conf = 0.0
    else:
        mean_conf = float(sum(confidences) / len(confidences))
        
    return torch.tensor(1.0 - mean_conf, device=enhanced_images_tensor.device, requires_grad=True)
