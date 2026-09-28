import os
import numpy as np
import cv2
from pathlib import Path
from udcp import get_transmission_map
from synthetic_degradation import apply_underwater_degradation
from dataset_config import get_available_dataset

def main():
    print("=== Phase 0 Verification Test ===")
    
    # 1. Dataset fallback check
    dataset_name, dataset_path = get_available_dataset()
    print(f"[1] Dataset Check: Available dataset = {dataset_name}")
    
    # 2. Generate a synthetic sample image
    h, w = 256, 256
    sample_img = np.zeros((h, w, 3), dtype=np.float32)
    # Draw colorful shapes
    cv2.rectangle(sample_img, (30, 30), (120, 120), (0.8, 0.2, 0.2), -1)
    cv2.circle(sample_img, (180, 180), 50, (0.2, 0.8, 0.2), -1)
    
    # 3. Apply synthetic underwater degradation
    degraded = apply_underwater_degradation(sample_img, noise_level_db=10)
    print(f"[2] Synthetic Degradation: Output shape {degraded.shape}, min={degraded.min():.3f}, max={degraded.max():.3f}")
    
    # 4. Compute UDCP transmission map
    t_map = get_transmission_map(degraded)
    print(f"[3] UDCP Transmission Map: Output shape {t_map.shape}, min={t_map.min():.3f}, max={t_map.max():.3f}")
    
    print("=== All Phase 0 Functions Executed Successfully ===")

if __name__ == "__main__":
    main()
