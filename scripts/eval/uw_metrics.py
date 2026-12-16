"""
No-Reference Underwater Image Quality Assessment Metrics:
- UIQM (Underwater Image Quality Measure) - Panetta et al., 2016
- UCIQE (Underwater Color Image Quality Evaluation) - Yang & Sowmya, 2015

Both operate on unpaired real-world underwater images without requiring a clean reference.
Higher values indicate better colorfulness, sharpness, and contrast.
"""

import cv2
import numpy as np


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] or uint8 [0, 255] RGB image to uint8 [0, 255]."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0 + 1e-5:
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        else:
            arr = np.clip(arr, 0.0, 255.0)
        arr = arr.astype(np.uint8)
    return arr


def compute_uciqe(img_rgb: np.ndarray) -> float:
    """
    Compute UCIQE in CIELab color space:
      UCIQE = c1 * sigma_c + c2 * con_l + c3 * mu_s
    where c1=0.4680, c2=0.2745, c3=0.2576.
    """
    rgb = _to_uint8_rgb(img_rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    # Chroma C = sqrt(a^2 + b^2)
    chroma = np.sqrt(a * a + b * b)
    sigma_c = float(np.std(chroma))

    # Luminance contrast: top 1% minus bottom 1% (1% - 99% quantile span)
    l_flat = L.flatten()
    q1, q99 = np.percentile(l_flat, [1.0, 99.0])
    con_l = float(q99 - q1) / 100.0  # Normalized [0, 1] luminance contrast

    # Saturation S = C / sqrt(C^2 + L^2)
    denom = np.sqrt(chroma * chroma + L * L) + 1e-6
    sat = chroma / denom
    mu_s = float(np.mean(sat))

    # Normalize sigma_c to standard [0, 1] scale matching Yang & Sowmya formulation
    uciqe = 0.4680 * (sigma_c / 100.0) + 0.2745 * con_l + 0.2576 * mu_s
    return float(uciqe)


def _uicm(rgb_f: np.ndarray) -> float:
    """Underwater Image Colorfulness Measure (UICM)."""
    R = rgb_f[:, :, 0]
    G = rgb_f[:, :, 1]
    B = rgb_f[:, :, 2]

    rg = R - G
    yb = 0.5 * (R + G) - B

    # Alpha-trimmed mean and variance (alpha = 0.1)
    def alpha_trimmed_stats(arr: np.ndarray, alpha: float = 0.1):
        flat = np.sort(arr.flatten())
        n = flat.size
        k = int(np.floor(alpha * n))
        trimmed = flat[k : n - k] if (n - 2 * k) > 0 else flat
        return float(np.mean(trimmed)), float(np.var(trimmed))

    mu_rg, var_rg = alpha_trimmed_stats(rg)
    mu_yb, var_yb = alpha_trimmed_stats(yb)

    return float(-0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb))


def _eme(channel: np.ndarray, block_size: int = 8) -> float:
    """Enhancement Measure Estimation (EME) over non-overlapping blocks."""
    h, w = channel.shape
    h_blocks = h // block_size
    w_blocks = w // block_size
    if h_blocks == 0 or w_blocks == 0:
        return 0.0

    cropped = channel[: h_blocks * block_size, : w_blocks * block_size]
    blocks = cropped.reshape(h_blocks, block_size, w_blocks, block_size).transpose(0, 2, 1, 3)
    b_max = blocks.max(axis=(2, 3))
    b_min = blocks.min(axis=(2, 3))

    valid = (b_min > 0) & (b_max > b_min)
    if not np.any(valid):
        return 0.0

    ratios = np.zeros_like(b_max, dtype=np.float64)
    ratios[valid] = np.log((b_max[valid] + 1e-6) / (b_min[valid] + 1e-6))
    return float((2.0 / (h_blocks * w_blocks)) * np.sum(ratios))


def _uism(rgb_f: np.ndarray) -> float:
    """Underwater Image Sharpness Measure (UISM) using Sobel edge maps."""
    weights = (0.299, 0.587, 0.114)
    uism = 0.0
    for c_idx, weight in enumerate(weights):
        ch = rgb_f[:, :, c_idx]
        sx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge_map = np.sqrt(sx * sx + sy * sy)
        gray_edge = edge_map * ch
        uism += weight * _eme(gray_edge, block_size=8)
    return float(uism)


def _uiconm(rgb_f: np.ndarray, block_size: int = 8) -> float:
    """Underwater Image Contrast Measure (UIConM) via log-AMEE."""
    gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    h, w = gray.shape
    h_blocks = h // block_size
    w_blocks = w // block_size
    if h_blocks == 0 or w_blocks == 0:
        return 0.0

    cropped = gray[: h_blocks * block_size, : w_blocks * block_size]
    blocks = cropped.reshape(h_blocks, block_size, w_blocks, block_size).transpose(0, 2, 1, 3)
    b_max = blocks.max(axis=(2, 3))
    b_min = blocks.min(axis=(2, 3))

    top = b_max - b_min
    bot = b_max + b_min
    valid = (bot > 1e-6) & (top > 1e-6)
    if not np.any(valid):
        return 0.0

    plip = top[valid] / (bot[valid] + 1e-6)
    log_amee = plip * np.log(plip + 1e-6)
    return float((-1.0 / (h_blocks * w_blocks)) * np.sum(log_amee))


def compute_uiqm(img_rgb: np.ndarray) -> float:
    """
    Compute UIQM = 0.0282 * UICM + 0.2953 * UISM + 3.5753 * UIConM.
    """
    rgb_f = _to_uint8_rgb(img_rgb).astype(np.float64)
    uicm = _uicm(rgb_f)
    uism = _uism(rgb_f)
    uiconm = _uiconm(rgb_f)
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def evaluate_no_reference(img_rgb: np.ndarray) -> dict:
    """Return both UIQM and UCIQE for an RGB image."""
    return {
        "uiqm": round(compute_uiqm(img_rgb), 4),
        "uciqe": round(compute_uciqe(img_rgb), 4),
    }
