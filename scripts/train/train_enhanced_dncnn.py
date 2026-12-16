import os
import sys
import argparse
from pathlib import Path

# Add project root to python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from scripts.train.losses import CombinedLoss
from scripts.train.detection_aware_loss import DetectionAwareLoss
from scripts.data.dataset_loader import UnderwaterDataset

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
LOGS_DIR = OUTPUTS_DIR / "logs"


def get_best_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_enhanced_dncnn(
    data_dir,
    epochs=10,
    batch_size=8,
    lr=1e-3,
    patch_size=128,
    max_samples=600,
    w_det=0.05,
    device=None,
):
    if device is None:
        device = get_best_device()

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(LOGS_DIR / "enhanced_dncnn"))

    # 1. Dataset & DataLoader (synthesizes realistic Jaffe-McGlamery degradation when degraded/ absent)
    sample_cap = max_samples if (max_samples and max_samples > 0) else None
    full_dataset = UnderwaterDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        is_train=True,
        synthesize_if_missing=True,
        max_samples=sample_cap,
    )
    val_size = max(int(len(full_dataset) * 0.15), 1)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    print(
        f"[train] Training Enhanced DnCNN (4-Ch [RGB+T], RDB+CBAM): "
        f"{train_size} train, {val_size} val | patch={patch_size} | device={device.upper()}"
    )

    # 2. Model, Loss, Optimizer & Scheduler
    model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    criterion = CombinedLoss(
        w_char=1.0,
        w_ssim=0.15,
        w_edge=0.10,
        w_perceptual=0.05,
        w_color=0.15,
        device=device,
    )

    det_criterion = None
    uw_ckpt = CHECKPOINTS_DIR / "yolov8_underwater.pt"
    if w_det > 0 and uw_ckpt.exists():
        try:
            from ultralytics import YOLO
            yolo_model = YOLO(str(uw_ckpt))
            det_criterion = DetectionAwareLoss(yolo_model, device=device, align_size=max(patch_size, 128))
            print(f"[train] Differentiable DetectionAwareLoss enabled (w_det={w_det}) using {uw_ckpt.name}")
        except Exception as e:
            print(f"[warning] Skipping DetectionAwareLoss: {e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    best_psnr = 0.0
    best_ckpt_path = CHECKPOINTS_DIR / "enhanced_dncnn_best.pt"

    # 3. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            stacked_input = batch["stacked_input"].to(device)  # [B, 4, H, W]
            clean = batch["clean"].to(device)                  # [B, 3, H, W]

            optimizer.zero_grad()
            output = model(stacked_input)
            loss, _ = criterion(output, clean)

            if det_criterion is not None:
                det_loss = det_criterion(output, clean)
                loss = loss + w_det * det_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * stacked_input.size(0)

        scheduler.step()
        train_loss = train_loss / train_size
        writer.add_scalar("Loss/Train_Combined", train_loss, epoch)

        # Validation Loop
        model.eval()
        val_psnr = 0.0
        val_ssim = 0.0
        with torch.no_grad():
            for batch in val_loader:
                stacked_input = batch["stacked_input"].to(device)
                clean = batch["clean"].to(device)
                output = model(stacked_input)

                clean_np = clean.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                output_np = output.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)

                val_psnr += psnr_metric(clean_np, output_np, data_range=1.0)
                val_ssim += ssim_metric(clean_np, output_np, channel_axis=2, data_range=1.0)

        val_psnr = val_psnr / val_size
        val_ssim = val_ssim / val_size
        writer.add_scalar("PSNR/Val_dB", val_psnr, epoch)
        writer.add_scalar("SSIM/Val", val_ssim, epoch)

        print(
            f"Epoch [{epoch}/{epochs}] - Loss: {train_loss:.5f} | "
            f"Val PSNR: {val_psnr:.2f} dB | Val SSIM: {val_ssim:.4f}"
        )

        if val_psnr > best_psnr or epoch == 1:
            best_psnr = val_psnr
            torch.save(model.state_dict(), best_ckpt_path)

    print(f"[train] Finished! Best Checkpoint saved to {best_ckpt_path} (Val PSNR: {best_psnr:.2f} dB)")
    writer.close()
    return best_ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "ruod"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--max_samples", type=int, default=600)
    parser.add_argument("--w_det", type=float, default=0.05)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    train_enhanced_dncnn(
        args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patch_size=args.patch_size,
        max_samples=args.max_samples,
        w_det=args.w_det,
        device=args.device,
    )
