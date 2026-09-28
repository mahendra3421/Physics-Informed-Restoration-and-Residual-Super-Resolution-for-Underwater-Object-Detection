import cv2
import numpy as np
import random
from pathlib import Path

def apply_underwater_degradation(img_rgb, noise_level_db=10):
    """
    Applies Jaffe-McGlamery underwater physical degradation model:
    - Depth-dependent attenuation (red channel absorbs fastest)
    - Forward & back-scattering (veil effect)
    - Gaussian noise based on noise_level_db
    
    img_rgb: HxWx3 float array in [0, 1]
    Returns: degraded_img_rgb (HxWx3 float in [0, 1])
    """
    h, w, c = img_rgb.shape
    
    # 1. Generate synthetic depth map (distance from camera: 1.0m to 5.0m)
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    depth_map = 2.0 + 1.5 * (xx**2 + yy**2) + random.uniform(0.1, 0.5)  # H x W depth in meters
    
    # 2. Attenuation coefficients for R, G, B underwater (m^-1)
    beta_r = random.uniform(0.3, 0.6)   # High absorption for Red
    beta_g = random.uniform(0.08, 0.15) # Low absorption for Green
    beta_b = random.uniform(0.05, 0.12) # Lowest absorption for Blue
    
    beta = np.array([beta_r, beta_g, beta_b])  # 3-element vector
    
    # Direct signal attenuation: E_d(x) = E_0(x) * exp(-beta * d(x))
    attenuation = np.exp(-depth_map[:, :, None] * beta[None, None, :])
    direct_signal = img_rgb * attenuation
    
    # 3. Backscattering veil: B(x) = B_inf * (1 - exp(-beta * d(x)))
    # Ambient water light B_inf (typically greenish-blue)
    b_inf = np.array([random.uniform(0.05, 0.15), random.uniform(0.4, 0.7), random.uniform(0.5, 0.8)])
    veil = b_inf[None, None, :] * (1.0 - attenuation)
    
    degraded = direct_signal + veil
    
    # 4. Add Gaussian noise based on noise_level_db
    if noise_level_db > 0:
        signal_power = np.mean(degraded ** 2)
        noise_power = signal_power / (10 ** (noise_level_db / 10.0))
        sigma = np.sqrt(noise_power)
        noise = np.random.normal(0, sigma, degraded.shape)
        degraded = degraded + noise
        
    return np.clip(degraded, 0.0, 1.0)

def generate_synthetic_pair(image_path, noise_level_db=10):
    """
    Reads a clean image and returns (clean_rgb, degraded_rgb) as 0-1 float numpy arrays.
    """
    clean_bgr = cv2.imread(str(image_path))
    if clean_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    degraded_rgb = apply_underwater_degradation(clean_rgb, noise_level_db=noise_level_db)
    return clean_rgb, degraded_rgb
