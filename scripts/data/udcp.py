import cv2
import numpy as np
from pathlib import Path

def get_dark_channel(img, patch_size=15):
    """
    img: HxWx3 float array, values 0-1.
    Uses only G, B channels because Red is absorbed fastest underwater.
    """
    gb_min = np.minimum(img[:, :, 1], img[:, :, 2])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(gb_min, kernel)
    return dark_channel

def estimate_water_light(img, dark_channel, top_percent=0.001):
    """
    Estimates background water light [R, G, B] from top brightest pixels in dark channel.
    """
    h, w = dark_channel.shape
    num_pixels = int(max(h * w * top_percent, 1))
    flat_dark = dark_channel.flatten()
    flat_img = img.reshape(h * w, 3)
    indices = np.argsort(flat_dark)[-num_pixels:]
    return np.mean(flat_img[indices], axis=0)

def compute_transmission(img, water_light, omega=0.95, patch_size=15):
    """
    Computes transmission map using normalized image and UDCP dark channel.
    """
    normalized = img / (water_light + 1e-6)
    dark_channel = get_dark_channel(normalized, patch_size)
    transmission = 1.0 - omega * dark_channel
    return np.clip(transmission, 0.1, 1.0)

def refine_transmission(img_gray, transmission, radius=40, eps=1e-3):
    """
    Guided filter refinement — smooths transmission map while preserving object edges.
    """
    if hasattr(cv2, 'ximgproc'):
        return cv2.ximgproc.guidedFilter(
            guide=(img_gray * 255).astype(np.uint8),
            src=(transmission * 255).astype(np.uint8),
            radius=radius, eps=eps
        ) / 255.0
    else:
        # Fallback to bilateral filter if cv2.ximgproc is not available
        return cv2.bilateralFilter(
            (transmission * 255).astype(np.uint8),
            d=9, sigmaColor=75, sigmaSpace=75
        ) / 255.0

def get_transmission_map(image_path_or_array, max_dim=512):
    """
    Calculates refined UDCP transmission map for a given image path or RGB numpy array (0-1 float).
    Downscales large images temporarily to `max_dim` before guided filtering for real-time speed,
    then upsamples smoothly back to original resolution.
    Returns single-channel H x W numpy float array (0-1).
    """
    if isinstance(image_path_or_array, (str, Path)):
        img = cv2.imread(str(image_path_or_array)).astype(np.float32) / 255.0
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = image_path_or_array.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0

    orig_h, orig_w = img.shape[:2]
    scale = 1.0
    if max_dim and max(orig_h, orig_w) > max_dim:
        scale = max_dim / float(max(orig_h, orig_w))
        work_w = max(int(round(orig_w * scale)), 32)
        work_h = max(int(round(orig_h * scale)), 32)
        work_img = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_img = img

    gray = cv2.cvtColor((work_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dark = get_dark_channel(work_img)
    water_light = estimate_water_light(work_img, dark)
    t = compute_transmission(work_img, water_light)
    t_refined = refine_transmission(gray, t)

    if scale != 1.0:
        t_refined = cv2.resize(t_refined, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    return np.clip(t_refined, 0.1, 1.0).astype(np.float32)
