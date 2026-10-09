import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.udcp import get_transmission_map

def enhance_and_detect(image_rgb, enhance_model, yolo_model, threshold=0.5, max_retries=2, device="cpu"):
    """
    End-to-End Pipeline with Confidence-Threshold Feedback Loop:
    1. Computes UDCP transmission map T
    2. Runs 4-channel Enhanced DnCNN restoration
    3. Runs YOLOv8 detector
    4. If max confidence < threshold, re-enhances (up to max_retries) before final output.
    """
    current_img = image_rgb.copy()
    enhance_model.eval()
    
    for attempt in range(max_retries + 1):
        # 1. UDCP transmission map
        t_map = get_transmission_map(current_img)
        
        # 2. 4-channel PyTorch tensor
        img_tensor = torch.from_numpy(current_img.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        trans_tensor = torch.from_numpy(t_map[np.newaxis, :, :]).unsqueeze(0).float().to(device)
        stacked_input = torch.cat([img_tensor, trans_tensor], dim=1)
        
        # 3. Restoration forward pass
        with torch.no_grad():
            restored_tensor = enhance_model(stacked_input)
            restored_rgb = restored_tensor.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            
        # 4. YOLOv8 detection forward pass
        restored_u8 = (restored_rgb * 255).astype(np.uint8)
        results = yolo_model.predict(restored_u8, device=device, verbose=False)[0]
        
        # Check max confidence
        max_conf = 0.0
        if hasattr(results, 'boxes') and results.boxes is not None and len(results.boxes) > 0:
            max_conf = float(results.boxes.conf.max().item())
            
        if max_conf >= threshold or attempt == max_retries:
            return restored_rgb, results, attempt + 1
            
        # Low confidence: use current restored image as input for next retry iteration
        current_img = restored_rgb.copy()
        
    return current_img, results, max_retries + 1
