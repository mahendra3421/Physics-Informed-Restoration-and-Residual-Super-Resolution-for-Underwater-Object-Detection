import os
import cv2
import numpy as np
from pathlib import Path
from synthetic_degradation import apply_underwater_degradation
from udcp import get_transmission_map

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_TINY_DIR = PROJECT_ROOT / "data" / "processed" / "tiny_dataset"

def generate_synthetic_image(idx, size=(256, 256)):
    """Generates a synthetic clean image with geometric shapes & textures."""
    np.random.seed(idx)
    img = np.ones((size[0], size[1], 3), dtype=np.float32) * 0.9
    
    # Add random colorful shapes (fish-like / coral-like objects)
    for _ in range(np.random.randint(3, 8)):
        color = (float(np.random.uniform(0.1, 0.9)), float(np.random.uniform(0.1, 0.9)), float(np.random.uniform(0.1, 0.9)))
        center = (int(np.random.randint(20, size[1]-20)), int(np.random.randint(20, size[0]-20)))
        radius = int(np.random.randint(15, 45))
        cv2.circle(img, center, radius, color, -1)
        
    for _ in range(np.random.randint(2, 5)):
        color = (float(np.random.uniform(0.1, 0.9)), float(np.random.uniform(0.1, 0.9)), float(np.random.uniform(0.1, 0.9)))
        pt1 = (int(np.random.randint(10, size[1]-10)), int(np.random.randint(10, size[0]-10)))
        pt2 = (int(np.random.randint(10, size[1]-10)), int(np.random.randint(10, size[0]-10)))
        cv2.rectangle(img, pt1, pt2, color, -1)
        
    return img.astype(np.float32)

def create_synthetic_dataset(output_dir, num_samples=40, size=(256, 256)):
    """Creates clean, degraded, and pre-computed transmission maps."""
    output_dir = Path(output_dir)
    clean_dir = output_dir / "clean"
    degraded_dir = output_dir / "degraded"
    trans_dir = output_dir / "transmission"
    
    clean_dir.mkdir(parents=True, exist_ok=True)
    degraded_dir.mkdir(parents=True, exist_ok=True)
    trans_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[synthetic] Generating {num_samples} synthetic paired images in {output_dir}...")
    
    for i in range(num_samples):
        clean_img = generate_synthetic_image(i, size=size)
        noise_db = int(np.random.choice([5, 10, 15, 20]))
        degraded_img = apply_underwater_degradation(clean_img, noise_level_db=noise_db).astype(np.float32)
        trans_map = get_transmission_map(degraded_img).astype(np.float32)
        
        filename = f"sample_{i:04d}.png"
        clean_u8 = (np.clip(clean_img, 0, 1) * 255).astype(np.uint8)
        degraded_u8 = (np.clip(degraded_img, 0, 1) * 255).astype(np.uint8)
        trans_u8 = (np.clip(trans_map, 0, 1) * 255).astype(np.uint8)
        
        clean_bgr = cv2.cvtColor(clean_u8, cv2.COLOR_RGB2BGR)
        degraded_bgr = cv2.cvtColor(degraded_u8, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(str(clean_dir / filename), clean_bgr)
        cv2.imwrite(str(degraded_dir / filename), degraded_bgr)
        cv2.imwrite(str(trans_dir / f"sample_{i:04d}_trans.png"), trans_u8)
        
    print(f"[synthetic] Successfully created dataset with {num_samples} samples!")

if __name__ == "__main__":
    create_synthetic_dataset(OUTPUT_TINY_DIR, num_samples=40, size=(256, 256))
