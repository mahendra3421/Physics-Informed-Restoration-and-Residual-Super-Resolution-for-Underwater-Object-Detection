# Physics Informed Restoration and Residual Super-Resolution for Underwater Object Detection

End-to-end physics-informed underwater image restoration, $2\times$ residual pixel-shuffle super-resolution, domain-adapted YOLOv8n marine object detection, and an interactive **3D Ocean FastAPI + React dashboard**.

---

## Architecture Overview

1. **UDCP Physics Preprocessing** (`scripts/data/udcp.py`): Estimates underwater medium transmission $T(x)$ strictly from green and blue channels using guided edge filtering (`max_dim=512` optimization) and stacks it with RGB to form a 4-channel `[R, G, B, T]` input.
2. **Enhanced DnCNN Backbone** (`models/denoising/enhanced_dncnn.py`): Residual Dense Blocks (`RDB`, growth rate 32) + Convolutional Block Attention Modules (`CBAM`) trained with Charbonnier, SSIM, Sobel Edge, Color Consistency, and differentiable Detection-Aware losses (`scripts/train/losses.py`, `scripts/train/detection_aware_loss.py`).
3. **$2\times$ Residual PixelShuffle SR Head** (`models/denoising/sr_head.py`): Bilinear $2\times$ skip connection paired with zero-initialized sub-pixel convolution (`PixelShuffle`) to recover fine contours for small benthic targets.
4. **Domain-Adapted YOLOv8n Marine Detector** (`outputs/checkpoints/yolov8_underwater.pt`): Trained on class-stratified RUOD imagery across all 10 marine categories (`holothurian`, `echinus`, `scallop`, `starfish`, `fish`, `corals`, `diver`, `cuttlefish`, `turtle`, `jellyfish`), domain-adapted on Raw + Enhanced + $2\times$ SR imagery, and paired with a confidence-triggered feedback loop (`scripts/inference/pipeline.py`).
5. **Interactive 3D Ocean Dashboard & Video Pipeline** (`app/backend/main.py`, `app/frontend/src/App.js`):
   - Real-time **3D Ocean & ROV Perception Viewport** (`OceanScene3D.js`) with drag-to-orbit camera and sonar sweep mode.
   - **Drag Before/After Compare Slider** (`ImageCompareSlider.js`) comparing Raw vs. Restored or UDCP Transmission Map $T(x)$.
   - **Interactive Detection Spotlight** highlighting bounding boxes on hover/click, plus **H.264 (`avc1`) video clip processing** with keyframe lightbox inspection.

---

## Quick Start

```bash
chmod +x run.sh
./run.sh
```

- **3D Ocean Dashboard:** `http://localhost:3000`
- **FastAPI Backend & Docs:** `http://localhost:8000/docs`

### Python Environment Setup (Fresh Clone)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cd app/frontend
npm install
cd ../..
```

---

## Training & Evaluation Commands

```bash
# 1. Train 4-Channel Enhanced DnCNN (auto-detects CUDA / Apple MPS / CPU)
./venv/bin/python scripts/train/train_enhanced_dncnn.py --epochs 8 --batch_size 8 --max_samples 500

# 2. Train 2x Residual PixelShuffle SR Head
./venv/bin/python scripts/train/train_sr.py --epochs 8 --batch_size 8 --max_samples 500

# 3. Train Stratified 10-Class RUOD YOLOv8n Detector
./venv/bin/python scripts/train/train_99pct_accuracy.py --epochs 25 --imgsz 416 --batch 16

# 4. Domain-Adapt YOLOv8n Across Raw + Enhanced + 2x SR
./venv/bin/python scripts/train/finetune_yolo_domain_adapted.py --epochs 10 --num_train 600 --num_val 200

# 5. Run 4-Way Ground-Truth Ablation & System Checks
./venv/bin/python scripts/eval/eval_full_pipeline.py
./venv/bin/python scripts/eval/run_performance_test.py
./venv/bin/python scripts/inference/test_full_system.py
```

---

## Pre-Trained Checkpoints Included

Located in `outputs/checkpoints/`:
- `dncnn_baseline_best.pt` — 17-layer RGB DnCNN baseline
- `enhanced_dncnn_best.pt` — 4-channel `[R, G, B, T]` Enhanced DnCNN (`RDB + CBAM`)
- `sr_head_best.pt` — $2\times$ Residual PixelShuffle SR head
- `enhanced_dncnn_sr_best.pt` — Combined restoration + SR module
- `yolov8_underwater.pt` — Domain-adapted 10-class RUOD YOLOv8n detector

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
