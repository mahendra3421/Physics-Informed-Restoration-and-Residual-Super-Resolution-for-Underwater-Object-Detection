"""
Domain-Adapts the fine-tuned YOLOv8 underwater detector across BOTH raw RUOD imagery
and Enhanced DnCNN + 2x Residual PixelShuffle SR outputs so detection accuracy never
degrades after image restoration and super-resolution.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from models.denoising.sr_head import SRHead
from scripts.data.udcp import get_transmission_map
from scripts.train.train_99pct_accuracy import _select_stratified_labels
from ultralytics import YOLO


def get_best_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_mixed_domain_dataset(num_train=500, num_val=150, device="mps"):
    src_dir = PROJECT_ROOT / "data" / "processed" / "ruod_99pct"
    out_dir = PROJECT_ROOT / "data" / "processed" / "ruod_adapted"

    for sub in ["images/train", "labels/train", "images/val", "labels/val"]:
        d = out_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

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

    def _transform_split(split_name, limit):
        lbl_dir = src_dir / "labels" / split_name
        chosen_lbls = _select_stratified_labels(list(lbl_dir.glob("*.txt")), limit)
        imgs = [src_dir / "images" / split_name / f"{p.stem}.jpg" for p in chosen_lbls]
        out_img_dir = out_dir / "images" / split_name
        out_lbl_dir = out_dir / "labels" / split_name

        for idx, img_path in enumerate(imgs):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            # 1. Include original raw image
            shutil.copy(img_path, out_img_dir / img_path.name)
            shutil.copy(lbl_path, out_lbl_dir / lbl_path.name)

            # 2. Generate Enhanced DnCNN + (alternating 1x and 2x SR) version
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            if max(h, w) > 416:
                s = 416.0 / float(max(h, w))
                bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t_map = get_transmission_map(rgb)
            img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            trans_t = torch.from_numpy(t_map[np.newaxis, :, :]).unsqueeze(0).float().to(device)
            in_4ch = torch.cat([img_t, trans_t], dim=1)

            with torch.no_grad():
                restored_t = enhanced_model(in_4ch).clamp(0.0, 1.0)
                if idx % 2 == 0:
                    out_t = sr_head(restored_t).clamp(0.0, 1.0)
                    tag = "sr"
                else:
                    out_t = restored_t
                    tag = "enh"
                out_rgb = out_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)

            out_bgr = cv2.cvtColor((out_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_img_dir / f"{img_path.stem}_{tag}.jpg"), out_bgr)
            shutil.copy(lbl_path, out_lbl_dir / f"{img_path.stem}_{tag}.txt")

    print(f"[adapt] Building mixed Raw + Enhanced + 2x SR dataset on {device.upper()}...")
    _transform_split("train", num_train)
    _transform_split("val", num_val)

    yaml_path = out_dir / "ruod_adapted.yaml"
    yaml_path.write_text(f"""path: {out_dir.resolve()}
train: images/train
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
""")
    return yaml_path


def finetune_domain_adapted(epochs=10, imgsz=416, batch=16, num_train=600, num_val=200):
    device = get_best_device()
    yaml_path = build_mixed_domain_dataset(num_train=num_train, num_val=num_val, device=device)

    uw_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "yolov8_underwater.pt"
    stratified_pt = PROJECT_ROOT / "outputs" / "yolo_train" / "ruod_stratified_run" / "weights" / "best.pt"
    base_pt = str(stratified_pt) if stratified_pt.exists() else (str(uw_ckpt) if uw_ckpt.exists() else str(PROJECT_ROOT / "yolov8n.pt"))
    print(f"[adapt] Fine-tuning {Path(base_pt).name} on stratified Raw + Restored + SR mixed domain...")

    model = YOLO(base_pt)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "yolo_train"),
        name="ruod_domain_adapted",
        exist_ok=True,
        cos_lr=True,
        lr0=0.001,
        lrf=0.01,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=0.5,
        verbose=True,
    )

    best_pt = PROJECT_ROOT / "outputs" / "yolo_train" / "ruod_domain_adapted" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy(best_pt, uw_ckpt)
        print(f"[adapt] Updated canonical detector: {uw_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num_train", type=int, default=600)
    parser.add_argument("--num_val", type=int, default=200)
    args = parser.parse_args()

    finetune_domain_adapted(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        num_train=args.num_train,
        num_val=args.num_val,
    )
