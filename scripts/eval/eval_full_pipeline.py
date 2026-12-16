import os
import sys
import time
import shutil
import cv2
import torch
import numpy as np
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from models.denoising.sr_head import SRHead, EnhancedDnCNN_SR
from scripts.data.dataset_loader import UnderwaterDataset
from scripts.data.udcp import get_transmission_map
from scripts.inference.pipeline import enhance_and_detect
from scripts.eval.uw_metrics import compute_uiqm, compute_uciqe
from ultralytics import YOLO


def get_best_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _transform_image(degraded_rgb, enhanced_model, sr_head, yolo_model, use_enhance, use_sr, use_feedback, device):
    """Run one configuration on a [0,1] RGB float array and return (proc_img_rgb, latency_s)."""
    t0 = time.time()
    if not use_enhance:
        proc_img = degraded_rgb
        u8 = (proc_img * 255).astype(np.uint8)
        _ = yolo_model.predict(u8, conf=0.25, device=device, verbose=False)[0]
    elif use_feedback:
        proc_img, _, _ = enhance_and_detect(
            degraded_rgb,
            enhanced_model,
            yolo_model,
            sr_model=sr_head if use_sr else None,
            use_sr=use_sr,
            threshold=0.45,
            yolo_conf=0.25,
            device=device,
        )
    else:
        t_map = get_transmission_map(degraded_rgb)
        deg_t = torch.from_numpy(degraded_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        trans_t = torch.from_numpy(t_map[np.newaxis, :, :]).unsqueeze(0).float().to(device)
        in_4ch = torch.cat([deg_t, trans_t], dim=1)

        with torch.no_grad():
            restored_t = enhanced_model(in_4ch).clamp(0.0, 1.0)
            if use_sr and sr_head is not None:
                proc_t = sr_head(restored_t).clamp(0.0, 1.0)
            else:
                proc_t = restored_t
            proc_img = proc_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)

        u8 = (proc_img * 255).astype(np.uint8)
        _ = yolo_model.predict(u8, conf=0.25, device=device, verbose=False)[0]

    return proc_img, (time.time() - t0)


def _evaluate_ground_truth_yolo(
    val_img_paths,
    val_lbl_dir,
    cache_dir,
    enhanced_model,
    sr_head,
    yolo_model,
    use_enhance,
    use_sr,
    use_feedback,
    device,
):
    """
    Applies the given configuration to real RUOD validation images, writes them into a
    temporary YOLO validation folder alongside their ground-truth labels, and runs
    Ultralytics' authentic IoU-matched `val()` to compute true Precision, Recall,
    mAP@0.5, and mAP@0.5:0.95 alongside no-reference UIQM and UCIQE.
    """
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    img_out_dir = cache_dir / "images" / "val"
    lbl_out_dir = cache_dir / "labels" / "val"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    uiqm_vals, uciqe_vals, latencies = [], [], []

    for img_path in val_img_paths:
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        # Resize large images to max 416px wide before optional 2x SR for consistent benchmark speed
        h, w = bgr.shape[:2]
        if w > 416:
            new_h = int(h * (416.0 / w))
            bgr = cv2.resize(bgr, (416, new_h), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        proc_rgb, lat = _transform_image(
            rgb, enhanced_model, sr_head, yolo_model, use_enhance, use_sr, use_feedback, device
        )
        latencies.append(lat)

        proc_u8 = (np.clip(proc_rgb, 0.0, 1.0) * 255).astype(np.uint8)
        uiqm_vals.append(compute_uiqm(proc_u8))
        uciqe_vals.append(compute_uciqe(proc_u8))

        cv2.imwrite(str(img_out_dir / img_path.name), cv2.cvtColor(proc_u8, cv2.COLOR_RGB2BGR))
        shutil.copy(lbl_path, lbl_out_dir / lbl_path.name)

    yaml_path = cache_dir / "eval.yaml"
    yaml_content = f"""path: {cache_dir.resolve()}
train: images/val
val: images/val

names:
  0: holothurian
  1: echinus
  2: scallop
  3: starfish
  4: fish
  5: corals
  6: diver
  7: cuttlefish
  8: turtle
  9: jellyfish
"""
    yaml_path.write_text(yaml_content)

    val_res = yolo_model.val(data=str(yaml_path), imgsz=416, batch=8, device=device, verbose=False, plots=False)
    prec = float(val_res.box.mp)
    rec = float(val_res.box.mr)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    return {
        "precision": prec,
        "recall": rec,
        "map50": map50,
        "map50_95": map50_95,
        "uiqm": float(np.mean(uiqm_vals)) if uiqm_vals else 0.0,
        "uciqe": float(np.mean(uciqe_vals)) if uciqe_vals else 0.0,
        "latency": float(np.mean(latencies)) if latencies else 0.0,
    }


def run_full_ablation_study(data_dir=None, num_paired=15, num_yolo_val=40, device=None):
    if device is None:
        device = get_best_device()
    if data_dir is None:
        data_dir = PROJECT_ROOT / "data" / "processed" / "ruod"
    data_dir = Path(data_dir)

    uw_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "yolov8_underwater.pt"
    yolo_path = str(uw_ckpt) if uw_ckpt.exists() else "yolov8n.pt"
    yolo_model = YOLO(yolo_path)

    enhanced_model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    e_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "enhanced_dncnn_best.pt"
    if e_ckpt.exists():
        enhanced_model.load_state_dict(torch.load(e_ckpt, map_location=device))
    enhanced_model.eval()

    sr_head = SRHead(channels=3, upscale_factor=2, features=64).to(device)
    sr_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "sr_head_best.pt"
    if sr_ckpt.exists():
        sr_head.load_state_dict(torch.load(sr_ckpt, map_location=device))
    sr_head.eval()

    paired_dataset = UnderwaterDataset(
        data_dir=data_dir, patch_size=256, is_train=False, synthesize_if_missing=True, max_samples=num_paired
    )

    # Real RUOD validation images for authentic IoU-matched mAP
    val_img_dir = PROJECT_ROOT / "data" / "processed" / "ruod_99pct" / "images" / "val"
    val_lbl_dir = PROJECT_ROOT / "data" / "processed" / "ruod_99pct" / "labels" / "val"
    if not val_img_dir.exists():
        val_img_dir = data_dir / "images" / "test"
        val_lbl_dir = data_dir / "labels" / "test"

    val_imgs = sorted(list(val_img_dir.glob("*.jpg")))[:num_yolo_val]
    cache_root = PROJECT_ROOT / "outputs" / "eval_cache"

    configs = [
        ("1. Raw Image + YOLOv8 (Baseline)", False, False, False),
        ("2. Enhanced DnCNN + YOLOv8", True, False, False),
        ("3. Enhanced DnCNN + 2x SR + YOLOv8", True, True, False),
        ("4. Full Proposed (Enhanced + SR + Feedback)", True, True, True),
    ]

    print("\n" + "=" * 124)
    print(f"                  FULL PIPELINE 4-WAY ABLATION STUDY (DEVICE={device.upper()} | DETECTOR={Path(yolo_path).name})")
    print("=" * 124)
    print(
        f" {'Configuration':<44} | {'PSNR(dB)':>8} | {'SSIM':>6} | {'UIQM':>6} | {'UCIQE':>6} | "
        f"{'Prec':>6} | {'Recall':>6} | {'mAP@0.5':>7} | {'Lat(s)':>6}"
    )
    print("-" * 124)

    results = {}

    for idx, (name, use_enhance, use_sr, use_feedback) in enumerate(configs):
        psnr_list, ssim_list = [], []
        for i in range(len(paired_dataset)):
            sample = paired_dataset[i]
            clean = sample["clean"].numpy().transpose(1, 2, 0)
            degraded = sample["degraded"].numpy().transpose(1, 2, 0)

            proc_img, _ = _transform_image(
                degraded, enhanced_model, sr_head, yolo_model, use_enhance, use_sr, use_feedback, device
            )
            if proc_img.shape != clean.shape:
                clean_eval = cv2.resize(clean, (proc_img.shape[1], proc_img.shape[0]))
            else:
                clean_eval = clean

            psnr_list.append(psnr_metric(clean_eval, proc_img, data_range=1.0))
            ssim_list.append(ssim_metric(clean_eval, proc_img, channel_axis=2, data_range=1.0))

        gt_metrics = _evaluate_ground_truth_yolo(
            val_imgs,
            val_lbl_dir,
            cache_root / f"cfg_{idx + 1}",
            enhanced_model,
            sr_head,
            yolo_model,
            use_enhance,
            use_sr,
            use_feedback,
            device,
        )

        avg_p = float(np.mean(psnr_list))
        avg_s = float(np.mean(ssim_list))
        print(
            f" {name:<44} | {avg_p:8.2f} | {avg_s:6.4f} | {gt_metrics['uiqm']:6.3f} | {gt_metrics['uciqe']:6.4f} | "
            f"{gt_metrics['precision']:6.4f} | {gt_metrics['recall']:6.4f} | {gt_metrics['map50']:7.4f} | {gt_metrics['latency']:6.3f}"
        )

        results[name] = {
            "psnr": avg_p,
            "ssim": avg_s,
            **gt_metrics,
        }

    print("=" * 124 + "\n")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    return results


if __name__ == "__main__":
    run_full_ablation_study()
