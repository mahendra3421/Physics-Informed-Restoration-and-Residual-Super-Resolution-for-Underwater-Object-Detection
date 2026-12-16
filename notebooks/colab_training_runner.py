"""
Underwater Detection & Restoration - Colab GPU End-to-End Training Script
========================================================================
This script orchestrates the full training pipeline on Google Colab with GPU:
1. Environment verification & GPU setup (CUDA)
2. Fine-tuning Enhanced DnCNN on 4-Channel [R,G,B,T] inputs (30 epochs)
3. Training 2x Residual PixelShuffle Super-Resolution Head (30 epochs)
4. Fine-tuning YOLOv8 detector on underwater classes (30 epochs)
5. Comprehensive 4-way Ablation & Generalization Study
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

def verify_gpu():
    print("=" * 70)
    print(" 1. HARDWARE & GPU ACCELERATION CHECK")
    print("=" * 70)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[device] CUDA GPU Detected: {gpu_name} ({vram:.2f} GB VRAM)")
        device = "cuda"
    elif torch.backends.mps.is_available():
        print("[device] Apple Silicon MPS Detected")
        device = "mps"
    else:
        print("[warning] No GPU detected. Running on CPU (slower).")
        device = "cpu"
    return device

def run_step(step_name, command_args):
    print("\n" + "=" * 70)
    print(f" {step_name.upper()}")
    print("=" * 70)
    cmd = [sys.executable] + command_args
    print(f"[exec] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"[error] Step '{step_name}' failed with return code {result.returncode}")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Run complete GPU training pipeline")
    parser.add_argument("--epochs_dncnn", type=int, default=30, help="Epochs for Enhanced DnCNN")
    parser.add_argument("--epochs_sr", type=int, default=30, help="Epochs for SR Head")
    parser.add_argument("--epochs_yolo", type=int, default=30, help="Epochs for YOLOv8")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for GPU")
    parser.add_argument("--data_dir", type=str, default="data/processed/ruod", help="Data directory")
    args = parser.parse_args()

    device = verify_gpu()
    batch_size = args.batch_size if device == "cuda" else 4

    # Step 1: Train Enhanced DnCNN (Phase 2)
    ok = run_step(
        "Step 1: Training Enhanced DnCNN (4-channel RDB + CBAM)",
        [
            "scripts/train/train_enhanced_dncnn.py",
            "--data_dir", args.data_dir,
            "--epochs", str(args.epochs_dncnn),
            "--batch_size", str(batch_size),
            "--lr", "1e-3"
        ]
    )
    if not ok:
        return

    # Step 2: Train Residual PixelShuffle SR Head (Phase 3)
    ok = run_step(
        "Step 2: Training 2x Residual PixelShuffle SR Head",
        [
            "scripts/train/train_sr.py",
            "--data_dir", args.data_dir,
            "--epochs", str(args.epochs_sr),
            "--batch_size", str(batch_size),
            "--lr", "5e-4"
        ]
    )
    if not ok:
        return

    # Step 3: Fine-tune YOLOv8 on Full RUOD Dataset
    ok = run_step(
        "Step 3: Fine-tuning YOLOv8 Underwater Object Detector",
        [
            "scripts/train/train_yolo.py",
            "--data_yaml", f"{args.data_dir}/ruod_dataset.yaml",
            "--model", "yolov8s.pt",
            "--epochs", str(args.epochs_yolo),
            "--imgsz", "640",
            "--batch", str(batch_size),
        ]
    )
    if not ok:
        return

    # Step 4: Run Full Ablation Study (Phase 4)
    run_step(
        "Step 4: Running Full Pipeline 4-Way Ablation Study",
        ["scripts/eval/eval_full_pipeline.py"]
    )

    print("\n" + "=" * 70)
    print(" 🎉 ALL PIPELINE STAGES COMPLETED SUCCESSFULLY!")
    print(" Best Checkpoints saved under: outputs/checkpoints/")
    print("=" * 70)

if __name__ == "__main__":
    main()
