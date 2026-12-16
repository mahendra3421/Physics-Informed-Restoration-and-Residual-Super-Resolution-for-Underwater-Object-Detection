import os
import sys
import time
from pathlib import Path

import cv2
import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.udcp import get_transmission_map


def enhance_and_detect(
    image_rgb,
    enhance_model,
    yolo_model,
    sr_model=None,
    use_sr=False,
    threshold=0.5,
    yolo_conf=0.25,
    max_retries=2,
    device="cpu",
    return_timings=False,
):
    """
    End-to-End Pipeline with Super-Resolution & Smart Confidence-Threshold Feedback Loop:
    1. Computes UDCP transmission map T
    2. Runs 4-channel Enhanced DnCNN restoration
    3. (Optional) Applies 2x Residual PixelShuffle Super-Resolution for fine object detail
    4. Runs YOLOv8 detector
    5. Smart Retry Gate: Only feeds restored image back into restoration loop when either
       borderline detections exist (0.12 <= max_conf < threshold) OR severe turbidity/haze
       is measured (mean_t < 0.35), avoiding 3x wasted compute on clean or empty water frames.
    """
    current_img = image_rgb.astype(np.float32).copy()
    if current_img.max() > 1.0:
        current_img = current_img / 255.0

    enhance_model.eval()
    if sr_model is not None:
        sr_model.eval()

    final_rgb = current_img
    results = None
    timings = {"udcp_ms": 0.0, "dncnn_ms": 0.0, "sr_ms": 0.0, "yolo_ms": 0.0}

    for attempt in range(max_retries + 1):
        # 1. UDCP transmission map
        t0 = time.time()
        t_map = get_transmission_map(current_img)
        mean_t = float(np.mean(t_map))
        timings["udcp_ms"] += (time.time() - t0) * 1000.0

        # 2. 4-channel PyTorch tensor
        img_tensor = torch.from_numpy(current_img.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        trans_tensor = torch.from_numpy(t_map[np.newaxis, :, :]).unsqueeze(0).float().to(device)
        stacked_input = torch.cat([img_tensor, trans_tensor], dim=1)

        # 3. Restoration forward pass
        with torch.no_grad():
            t0 = time.time()
            restored_tensor = enhance_model(stacked_input).clamp(0.0, 1.0)
            restored_rgb = restored_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            timings["dncnn_ms"] += (time.time() - t0) * 1000.0

            # Optional 2x Super-Resolution
            if use_sr and sr_model is not None:
                t0 = time.time()
                if hasattr(sr_model, "sr"):
                    sr_tensor = sr_model.sr(restored_tensor)
                else:
                    sr_tensor = sr_model(restored_tensor)
                final_rgb = sr_tensor.squeeze(0).clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
                timings["sr_ms"] += (time.time() - t0) * 1000.0
            else:
                final_rgb = restored_rgb

        # 4. YOLOv8 detection forward pass
        t0 = time.time()
        final_u8 = (final_rgb * 255).astype(np.uint8)
        results = yolo_model.predict(final_u8, conf=yolo_conf, device=device, verbose=False)[0]
        timings["yolo_ms"] += (time.time() - t0) * 1000.0

        # Check max confidence
        max_conf = 0.0
        if hasattr(results, "boxes") and results.boxes is not None and len(results.boxes) > 0:
            max_conf = float(results.boxes.conf.max().item())

        # Smart exit condition:
        # Stop if confident, max retries hit, or frame is clear & empty (avoid over-smoothing empty water)
        should_retry = (
            attempt < max_retries
            and max_conf < threshold
            and (max_conf >= 0.12 or mean_t < 0.35)
        )
        if not should_retry:
            if return_timings:
                return final_rgb, results, attempt + 1, {k: round(v, 2) for k, v in timings.items()}
            return final_rgb, results, attempt + 1

        # Borderline / hazy frame: refine 1x restored image in next iteration
        current_img = restored_rgb.copy()

    if return_timings:
        return final_rgb, results, max_retries + 1, {k: round(v, 2) for k, v in timings.items()}
    return final_rgb, results, max_retries + 1
