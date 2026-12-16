---
title: Underwater Object Detection
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: space_app.py
license: mit
---

# Physics Informed Restoration and Residual Super-Resolution for Underwater Object Detection

**🌐 Live Demo:** https://huggingface.co/spaces/mahendra3421/underwater-object-detection  
**📦 Repository:** https://github.com/mahendra3421/Physics-Informed-Restoration-and-Residual-Super-Resolution-for-Underwater-Object-Detection  
**📊 Dataset (RUOD):** https://github.com/dlut-dimt/RUOD

> **Research-Grade Implementation** — An integrated underwater perception system combining physics-informed optical restoration, $2\times$ residual super-resolution, domain-adapted YOLOv8n detection, and an interactive **3D Ocean FastAPI + React** web application.

---

## 🌟 Key Features

| Feature | Details |
|---------|---------|
| **Dataset** | RUOD benchmark (14,000 images: 9,800 train / 4,200 test, 10 marine classes) + Jaffe–McGlamery synthetic pairs |
| **Physics Prior** | Green-blue Underwater Dark Channel Prior (UDCP) transmission map $T(x)$ with guided edge filtering |
| **Restoration Backbone** | 4-channel `[R, G, B, T]` Enhanced DnCNN (`4 × [Residual Dense Block + CBAM]`) |
| **Super-Resolution** | Zero-initialized $2\times$ Residual PixelShuffle head (`SRHead`) over bilinear skip |
| **Loss Formulation** | Charbonnier + Differentiable SSIM + Sobel Edge + Color Consistency + Frozen-YOLO Detection-Aware loss |
| **Detection Model** | 10-class YOLOv8n (`3.01M` params) with class-stratified sampling & mixed-domain adaptation (Raw + Enhanced + $2\times$ SR) |
| **Adaptive Inference** | Smart confidence- & turbidity-gated feedback loop ($\tau_{\mathrm{fb}} = 0.45$, up to 2 retries) |
| **3D Ocean Web App** | FastAPI backend (`v2.0.0`) + React 3D Ocean & ROV dashboard (`OceanScene3D`, drag compare slider, H.264 video pipeline) |

---

## 📁 Project Structure

```text
underwater-detection/
│
├── app/
│   ├── backend/
│   │   └── main.py                   # FastAPI v2.0 server (auto CUDA/MPS/CPU, image + H.264 video)
│   └── frontend/
│       ├── public/index.html         # Dashboard HTML entry
│       ├── package.json              # React dependencies & scripts
│       └── src/
│           ├── App.js                # Main interactive dashboard + lightbox + detection spotlight
│           ├── App.css               # Ocean theme, 3D perspective cards & responsive layout
│           ├── index.js              # React mount point
│           └── components/
│               ├── OceanScene3D.js   # Interactive 3D ocean bathymetry + AUV sonar viewport
│               └── ImageCompareSlider.js # Drag-split Raw vs Restored / UDCP comparison slider
│
├── models/
│   └── denoising/
│       ├── dncnn_baseline.py         # Vanilla 17-layer RGB DnCNN baseline
│       ├── blocks.py                 # Residual Dense Block (RDB, growth=32)
│       ├── cbam.py                   # Channel Attention + Spatial Attention (CBAM)
│       ├── enhanced_dncnn.py         # 4-channel [R, G, B, T] EnhancedDnCNN
│       └── sr_head.py                # 2x Residual PixelShuffle SRHead & EnhancedDnCNN_SR
│
├── scripts/
│   ├── data/
│   │   ├── udcp.py                   # Green-blue UDCP transmission map + guided filter
│   │   ├── synthetic_degradation.py  # Jaffe–McGlamery physical underwater degradation generator
│   │   ├── dataset_loader.py         # Paired & on-the-fly 4-channel PyTorch Dataset
│   │   ├── convert_ruod_to_yolo.py   # RUOD COCO JSON -> YOLO format converter
│   │   ├── unify_annotations.py      # Bounding-box normalizer
│   │   └── ...                       # Dataset config & scaffolding helpers
│   ├── train/
│   │   ├── losses.py                 # Charbonnier + SSIM + SobelEdge + Color + optional VGG16 loss
│   │   ├── detection_aware_loss.py   # Differentiable frozen-YOLO alignment loss
│   │   ├── train_baseline_dncnn.py   # Vanilla DnCNN trainer
│   │   ├── train_enhanced_dncnn.py   # 4-channel EnhancedDnCNN trainer (AdamW + CosineLR)
│   │   ├── train_sr.py               # 2x SRHead trainer on frozen EnhancedDnCNN
│   │   ├── train_yolo.py             # Full RUOD YOLOv8 trainer (GPU/Colab)
│   │   ├── train_99pct_accuracy.py   # Stratified 10-class RUOD YOLOv8n trainer
│   │   └── finetune_yolo_domain_adapted.py # Mixed Raw + Enhanced + 2x SR domain adapter
│   ├── eval/
│   │   ├── uw_metrics.py             # No-reference UIQM & UCIQE metrics
│   │   ├── eval_baseline.py          # Baseline DnCNN PSNR/SSIM benchmark
│   │   ├── eval_enhanced.py          # Enhanced vs Baseline DnCNN benchmark
│   │   ├── eval_full_pipeline.py     # 4-way ground-truth ablation (PSNR, SSIM, UIQM, UCIQE, mAP)
│   │   └── run_performance_test.py   # Paired + real-ocean latency & visual composite benchmark
│   └── inference/
│       ├── pipeline.py               # End-to-end enhance_and_detect() + smart feedback loop
│       ├── test_full_system.py       # Automated 5-endpoint FastAPI verification suite
│       └── test_api_client.py        # CLI HTTP client test
│
├── notebooks/
│   ├── colab_training_runner.py      # End-to-end CUDA/Colab training orchestrator
│   └── Underwater_Detection_Colab_Training.ipynb
│
├── outputs/checkpoints/              # Pre-trained PyTorch & YOLOv8n weights (~12.2 MB total)
├── space_app.py                      # Hugging Face Spaces entry (3D React UI + FastAPI + /gradio)
├── packages.txt                      # System apt dependencies (ffmpeg, OpenGL libs)
├── requirements.txt                  # Python dependencies
├── run.sh                            # Single-command FastAPI + React launcher
├── LICENSE                           # MIT License
└── README.md                         # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-local.txt

# React frontend dependencies
cd app/frontend
npm install
cd ../..
```

### 2. Launch the 3D Ocean Web App (One Command)
```bash
chmod +x run.sh
./run.sh
```
- **Interactive 3D Dashboard:** `http://localhost:3000`
- **FastAPI Backend & Docs:** `http://localhost:8000/docs`

### 3. Prepare Dataset (Optional — For Retraining)
Download the official **RUOD** benchmark from [dlut-dimt/RUOD](https://github.com/dlut-dimt/RUOD) (or run `python scripts/data/download_dataset.py --dataset ruod`), place it under `data/RUOD/`, and convert annotations to YOLO format:
```bash
python scripts/data/convert_ruod_to_yolo.py
```

### 4. Train Models
```bash
# 1. Train 4-Channel Enhanced DnCNN (auto-detects CUDA / Apple MPS / CPU)
python scripts/train/train_enhanced_dncnn.py --epochs 8 --batch_size 8 --max_samples 500

# 2. Train 2x Residual PixelShuffle SR Head
python scripts/train/train_sr.py --epochs 8 --batch_size 8 --max_samples 500

# 3. Train Class-Stratified 10-Class YOLOv8n Detector
python scripts/train/train_99pct_accuracy.py --epochs 25 --imgsz 416 --batch 16

# 4. Domain-Adapt YOLOv8n Across Raw + Enhanced + 2x SR
python scripts/train/finetune_yolo_domain_adapted.py --epochs 10 --num_train 600 --num_val 200
```

**One-click Colab / CUDA GPU training:**
```bash
python notebooks/colab_training_runner.py --epochs_dncnn 30 --epochs_sr 30 --epochs_yolo 50 --batch_size 16
```

### 5. Run Evaluation & API Verification
```bash
python scripts/eval/eval_full_pipeline.py
python scripts/eval/run_performance_test.py
python scripts/inference/test_full_system.py
```

### 6. Deploy Live for Free (Hugging Face Spaces — ZeroGPU Free Tier + Optional Vercel)
The repository is pre-configured (`space_app.py`, `packages.txt`, `requirements.txt`, and prebuilt `app/frontend/build/`) to run on Hugging Face Spaces' **100% Free ZeroGPU tier**:
1. Create a new Space at `https://huggingface.co/new-space` and choose:
   - **Space SDK:** `Gradio` → **`Blank`**
   - **Space hardware:** **`ZeroGPU` (`Free`)** (or `CPU Basic` if available on your account)
   - **Visibility:** **`Public`**
2. Connect or push this repository. Hugging Face runs `space_app.py` with ZeroGPU (`@spaces.GPU`) for live Image Inspection (with built-in RUOD samples, UDCP transmission maps, optional $2\times$ SR, and detection tables) and H.264 Video Clip Processing.
3. *(Optional Vercel URL)* Import `app/frontend` into **Vercel** and set `REACT_APP_API_URL` to your Hugging Face Space URL.

---

## 🐠 Supported Marine Classes (10 — RUOD Benchmark)

`holothurian` (Sea Cucumber), `echinus` (Sea Urchin), `scallop`, `starfish`, `fish`, `corals`, `diver`, `cuttlefish`, `turtle`, `jellyfish`

---

## 📊 Evaluation Metrics

### Image Restoration (Paired Synthetic Benchmarks)
- **PSNR** — Peak Signal-to-Noise Ratio (dB)
- **SSIM** — Structural Similarity Index Measure

### Underwater Perceptual Quality (No-Reference Real Frames)
- **UCIQE** — Underwater Color Image Quality Evaluation (chroma, luminance contrast, saturation)
- **UIQM** — Underwater Image Quality Measure (colorfulness, Sobel sharpness, contrast)

### Object Detection & Efficiency
- **Precision**, **Recall**, **mAP@0.5**, **mAP@0.5:0.95**
- Per-stage latency (`udcp_ms`, `dncnn_ms`, `sr_ms`, `yolo_ms`) and **FPS**

---

## 🧠 Models Included

| Model | Architecture / Role | Notes |
|-------|---------------------|-------|
| `DnCNN` (`dncnn_baseline_best.pt`) | 17-layer 3-channel RGB CNN | Vanilla Gaussian denoising baseline |
| `EnhancedDnCNN` (`enhanced_dncnn_best.pt`) | 4-ch `[R,G,B,T]` + `4 × (RDB + CBAM)` | Core physics-informed restoration network |
| `SRHead` (`sr_head_best.pt`) | Bilinear $2\times$ skip + zero-init `PixelShuffle` | High-frequency detail upscaler |
| `EnhancedDnCNN_SR` (`enhanced_dncnn_sr_best.pt`) | Combined `EnhancedDnCNN` + `SRHead` | Joint restoration & $2\times$ super-resolution |
| `YOLOv8n` (`yolov8_underwater.pt`) | `3.01M`-param 10-class detector | Stratified + mixed-domain adapted detector |

---

## 🔍 Physics Injection & Detection-Aware Learning

Rather than running black-box RGB restoration, the pipeline:
- Injects an explicit **UDCP optical transmission map $T(x)$** computed from green and blue bands (`patch=15`, guided-filtered) so the restoration network directly sees depth-dependent turbidity.
- Couples restoration to downstream localization through a **differentiable frozen-YOLO loss** ($\mathcal{L} = \mathcal{L}_{\mathrm{rest}} + 0.05\,\mathcal{L}_{\mathrm{det}}$) alongside Charbonnier, SSIM, Sobel Edge, and Color Consistency objectives.
- Provides visual interpretability directly in the web dashboard via the **UDCP Transmission Map viewer**, **Drag Compare Slider**, and **interactive bounding-box spotlighting**.

---

## 🏆 Training Results & Benchmarks

Evaluated on **Apple M4 (MPS & CPU)** using Jaffe–McGlamery synthetic pairs and the **RUOD** dataset:

### Restoration Across Noise Levels (20 RUOD Patches, 5–20 dB)

| Noise (SNR) | Raw Degraded (PSNR / SSIM) | Vanilla DnCNN (PSNR / SSIM) | Enhanced DnCNN (PSNR / SSIM) | Gain vs. Vanilla DnCNN |
|:---:|:---:|:---:|:---:|:---:|
| **20 dB** | 17.72 dB / 0.3864 | 15.50 dB / 0.3914 | **24.44 dB / 0.8761** | **+8.94 dB** |
| **15 dB** | 16.90 dB / 0.1931 | 14.88 dB / 0.1964 | **24.63 dB / 0.8271** | **+9.76 dB** |
| **10 dB** | 14.95 dB / 0.0808 | 13.11 dB / 0.0818 | **24.25 dB / 0.6624** | **+11.14 dB** |
| **5 dB** | 12.34 dB / 0.0332 | 10.78 dB / 0.0339 | **21.30 dB / 0.3388** | **+10.52 dB** |

### 4-Way Pipeline Ablation & Unseen Test Evaluation

| Configuration | PSNR (dB) ↑ | SSIM ↑ | UCIQE ↑ | Precision | Recall | mAP@0.5 | Set |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Raw Image + YOLOv8n** | 17.15 | 0.171 | 0.334 | **0.744** | **0.569** | **0.631** | Val (40) |
| **Enhanced DnCNN + YOLOv8n** | 25.68 | 0.837 | 0.397 | 0.676 | 0.484 | 0.566 | Val (40) |
| **Enhanced DnCNN + 2× SR** | **25.77** | **0.891** | 0.407 | 0.629 | 0.496 | 0.548 | Val (40) |
| **Full Proposed (Not Adapted)** | — | — | — | — | — | 0.285 | Val (40) |
| **Full Proposed (Adapted)** | 25.12 | 0.885 | **0.422** | 0.726 | 0.432 | 0.516 | Val (40) |
| **Adapted Detector (Raw)** | — | — | — | 0.567 | 0.450 | **0.455** | **Unseen Test (4,000)** |

* **Warm Inference Latency (`320×180 → 640×360` w/ 2× SR):** **74–98 ms** (`10.2–13.5 FPS`) on Apple M4 MPS GPU; **317.4 ms** (`3.15 FPS`) on Apple M4 CPU.

---

## 🔄 Confidence-Triggered Feedback Logic

During inference, the feedback loop re-runs the $1\times$ restored image through UDCP + `EnhancedDnCNN` (up to `max_retries = 2`) only when:
- A borderline detection candidate is present ($0.12 \le c_{\max} < 0.45$), **or**
- Estimated medium turbidity is severe ($\text{mean}(T) < 0.35$ and $c_{\max} < 0.45$).

On real validation frames, this triggered on **20.0% (8/40)** of inputs and raised **Precision by +7.8 percentage points** (`0.639 → 0.717`), favoring high-precision robotic operation over aggressive recall.

---

## 📚 Reference & Foundations

> Improved over: **"Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising (DnCNN)"** (*Zhang et al., IEEE TIP 2017*) paired with heuristic CLAHE/SURF pipelines, and built upon:

1. **Underwater Dark Channel Prior (UDCP)** — *Drews et al., ICCVW 2013*
2. **Residual Dense Blocks (RDN / ESRGAN) & CBAM Attention** — *Zhang et al., CVPR 2018; Woo et al., ECCV 2018*
3. **Sub-Pixel Convolution (PixelShuffle)** — *Shi et al., CVPR 2016*
4. **Mixed-Domain Detection Adaptation & RUOD Benchmark** — *Saleem et al., WACVW 2026; Fu et al., Neurocomputing 2023*
5. **Interactive 3D Ocean FastAPI + React Deployment**

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.
