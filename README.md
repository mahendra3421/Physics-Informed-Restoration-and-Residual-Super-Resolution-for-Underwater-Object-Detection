# Enhancing Underwater Object Detection Using Advanced Deep Learning Technique

End-to-end physics-informed underwater image restoration, $2\times$ residual super-resolution, and marine object detection system deployed with FastAPI and React.

## Architecture Overview

1. **UDCP Physics Preprocessing** (`scripts/data/udcp.py`): Estimates underwater transmission map $T(x)$ from blue-green channels using guided filtering and constructs a 4-channel `[R, G, B, T]` tensor.
2. **Enhanced DnCNN Backbone** (`models/denoising/enhanced_dncnn.py`): Residual Dense Blocks (`RDB`) + Convolutional Block Attention Modules (`CBAM`) trained with Charbonnier, SSIM, Sobel Edge, Color Consistency, and differentiable Detection-Aware losses.
3. **$2\times$ Residual PixelShuffle SR Head** (`models/denoising/sr_head.py`): Bilinear skip connection + sub-pixel convolution to preserve small benthic targets.
4. **Fine-Tuned YOLOv8 Marine Detector** (`outputs/checkpoints/yolov8_underwater.pt`): Trained on 10 RUOD marine classes (`holothurian`, `echinus`, `scallop`, `starfish`, `fish`, `corals`, `diver`, `cuttlefish`, `turtle`, `jellyfish`) with a smart confidence-threshold feedback loop (`scripts/inference/pipeline.py`).
5. **Web Application** (`app/backend/main.py` & `app/frontend/src/App.js`): Supports image inspection, UDCP transmission visualization, built-in RUOD sample testing, live confidence threshold adjustment, UIQM/UCIQE quality metrics, and video clip processing.

## Quick Start (Run Web App)

```bash
chmod +x run.sh
./run.sh
```

- **Backend API:** `http://localhost:8000` (`/health`, `/model-info`, `/enhance-and-detect`, `/enhance-video`, `/sample-test`)
- **Frontend UI:** `http://localhost:3000`

## Training & Evaluation Commands

```bash
# 1. Train 4-Channel Enhanced DnCNN (auto-detects CUDA / Apple MPS / CPU)
./venv/bin/python scripts/train/train_enhanced_dncnn.py --epochs 10 --batch_size 8 --max_samples 500

# 2. Train 2x Residual PixelShuffle SR Head
./venv/bin/python scripts/train/train_sr.py --epochs 10 --batch_size 8 --max_samples 500

# 3. Train Stratified Balanced RUOD YOLOv8 Detector
./venv/bin/python scripts/train/train_99pct_accuracy.py --epochs 30 --imgsz 512 --batch 16

# 4. Run Full 4-Way Ablation (PSNR, SSIM, UIQM, UCIQE, True Ground-Truth mAP@0.5)
./venv/bin/python scripts/eval/eval_full_pipeline.py

# 5. Run End-to-End FastAPI & Pipeline Verification
./venv/bin/python scripts/inference/test_full_system.py
./venv/bin/python scripts/eval/run_performance_test.py
```
