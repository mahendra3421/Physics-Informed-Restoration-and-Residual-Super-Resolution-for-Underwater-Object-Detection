"""Hugging Face Spaces entry point (Gradio SDK + ZeroGPU).

Designed strictly for Hugging Face Spaces' Gradio/ZeroGPU lifecycle:
  - Imports `spaces` before torch/ultralytics
  - Defines `@spaces.GPU` handlers at module top-level
  - Launches cleanly via `demo.queue().launch(ssr_mode=False)` without port conflicts
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import spaces  # Preinstalled on Hugging Face ZeroGPU Spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn

    spaces = _DummySpaces()

import base64  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402
import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app.backend.main as backend_main  # noqa: E402


def _decode_b64_rgb(data_url: str) -> np.ndarray:
    b64_payload = data_url.split(",", 1)[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_payload))))


def _activate_gpu_if_available():
    backend_main._ensure_models_loaded()
    if torch.cuda.is_available() and backend_main.device != "cuda":
        backend_main.device = "cuda"
        backend_main.enhance_model = backend_main.enhance_model.to("cuda")
        backend_main.sr_head = backend_main.sr_head.to("cuda")


@spaces.GPU(duration=60)
def run_image_inference(image_rgb, use_sr: bool, conf_threshold: float):
    """Run UDCP + Enhanced DnCNN + optional 2x SR + YOLOv8 detection."""
    if image_rgb is None:
        return None, None, "Upload an image or click one of the RUOD sample presets.", []

    _activate_gpu_if_available()
    bgr_img = cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)
    res = backend_main._run_image_pipeline(
        bgr_img=bgr_img,
        use_sr=bool(use_sr),
        conf_threshold=float(conf_threshold),
    )

    t_map_rgb = _decode_b64_rgb(res["transmission_map_base64"])
    restored_rgb = _decode_b64_rgb(res["enhanced_image_base64"])
    qm = res["quality_metrics"]
    timings = res["stage_timings_ms"]

    summary = (
        f"**Device:** `{res['device'].upper()}` | "
        f"**Resolution:** `{res['input_resolution']}` -> `{res['output_resolution']}` | "
        f"**Total Latency:** `{res['latency_seconds']:.3f}s` "
        f"(UDCP `{timings['udcp_ms']:.1f}ms` · DnCNN `{timings['dncnn_ms']:.1f}ms` · "
        f"SR `{timings['sr_ms']:.1f}ms` · YOLO `{timings['yolo_ms']:.1f}ms`)\n\n"
        f"**Detections:** `{res['detections_count']}` marine targets | "
        f"**Feedback Retries:** `{res['retries_used']}` | "
        f"**UCIQE:** `{qm['raw_uciqe']:.4f}` -> `{qm['enhanced_uciqe']:.4f}` | "
        f"**UIQM:** `{qm['raw_uiqm']:.3f}` -> `{qm['enhanced_uiqm']:.3f}`"
    )

    rows = [
        [d["class_name"], f"{d['confidence'] * 100:.1f}%", str([round(v, 1) for v in d["bbox"]])]
        for d in res["detections"]
    ]
    return t_map_rgb, restored_rgb, summary, rows


@spaces.GPU(duration=120)
def run_video_inference(video_path: str, use_sr: bool, conf_threshold: float, max_frames: int):
    """Process an underwater video clip through restoration and YOLOv8 detection."""
    if not video_path:
        return None, "Please upload a video clip (.mp4, .mov, .webm, .avi)."

    _activate_gpu_if_available()
    out_file = Path(tempfile.mkdtemp()) / "enhanced_detected.mp4"
    res, _ = backend_main._run_video_pipeline(
        Path(video_path),
        use_sr=bool(use_sr),
        conf_threshold=float(conf_threshold),
        max_frames=int(max_frames),
        frame_stride=2,
        out_video_path=out_file,
    )

    counts = res.get("class_detection_counts", {})
    counts_str = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "None"
    summary = (
        f"**Device:** `{res['device'].upper()}` | **Codec:** `{res['codec']}` | "
        f"**Frames Processed:** `{res['frames_processed']}` @ `{res['output_fps']} FPS` | "
        f"**Resolution:** `{res['output_resolution']}` | **Latency:** `{res['latency_seconds']}s`\n\n"
        f"**Cumulative Detections:** {counts_str}"
    )
    return str(out_file), summary


def load_sample_image(sample_name: str):
    sample_path = backend_main._get_sample_dir() / sample_name
    if not sample_path.exists():
        return None
    return np.asarray(Image.open(sample_path).convert("RGB"))


OCEAN_HEADER_HTML = """
<style>
  /* Match local React Ocean theme (overrides Gradio default dark/orange theme) */
  :root, body, .gradio-container, .dark {
    --body-background-fill: #eef5fa !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f6fafd !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #d6e4f0 !important;
    --block-label-background-fill: #f6fafd !important;
    --block-label-text-color: #0f2537 !important;
    --block-title-text-color: #0f2537 !important;
    --body-text-color: #0f2537 !important;
    --body-text-color-subdued: #526a80 !important;
    --border-color-primary: #d6e4f0 !important;
    --color-accent: #0284c7 !important;
    --color-accent-soft: #e0f2fe !important;
    --button-primary-background-fill: linear-gradient(135deg, #0284c7, #0b6e87) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg, #0369a1, #075985) !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: #f6fafd !important;
    --button-secondary-background-fill-hover: #e0f2fe !important;
    --button-secondary-text-color: #0f2537 !important;
    --button-secondary-border-color: #d6e4f0 !important;
    --slider-color: #0284c7 !important;
    --checkbox-background-color: #ffffff !important;
    --checkbox-background-color-selected: #0284c7 !important;
    --checkbox-border-color: #94a3b8 !important;
    --checkbox-border-color-selected: #0284c7 !important;
    --input-background-fill: #f6fafd !important;
    --input-border-color: #d6e4f0 !important;
    --input-text-color: #0f2537 !important;
    --code-background-fill: #e0f2fe !important;
    --table-even-background-fill: #ffffff !important;
    --table-odd-background-fill: #f6fafd !important;
    --table-row-focus: #e0f2fe !important;
    --table-border-color: #d6e4f0 !important;
    color-scheme: light !important;
  }
  .gradio-container {
    background: radial-gradient(circle at 18% 0%, #e1effa 0%, #eef5fa 48%, #eaf2f8 100%) !important;
    color: #0f2537 !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
  }
  .gradio-container code,
  .gradio-container pre,
  .gradio-container .prose code {
    background-color: #e0f2fe !important;
    color: #075985 !important;
    border: 1px solid #bae6fd !important;
    border-radius: 6px !important;
    padding: 1px 6px !important;
    font-weight: 600 !important;
  }
  .gradio-container table,
  .gradio-container thead,
  .gradio-container tbody,
  .gradio-container tr,
  .gradio-container th,
  .gradio-container td,
  .gradio-container .table-wrap {
    background-color: #ffffff !important;
    color: #0f2537 !important;
    border-color: #d6e4f0 !important;
  }
  .gradio-container thead th {
    background-color: #f1f7fc !important;
    color: #0b6e87 !important;
    font-weight: 700 !important;
  }
  .gradio-container tbody tr:nth-child(even) td {
    background-color: #f8fbfe !important;
  }
  .gradio-container input[type="range"] {
    accent-color: #0284c7 !important;
  }
  .gradio-container input[type="number"],
  .gradio-container input[type="text"],
  .gradio-container textarea {
    background-color: #f6fafd !important;
    color: #0f2537 !important;
    border-color: #d6e4f0 !important;
  }
  .gradio-container input[type="checkbox"]:not(:checked) {
    background-color: #ffffff !important;
    border-color: #94a3b8 !important;
  }
  .gradio-container button.primary {
    background: linear-gradient(135deg, #0284c7, #0b6e87) !important;
    color: #ffffff !important;
    border: none !important;
  }
  .gradio-container .tab-nav button.selected {
    color: #0284c7 !important;
    border-bottom-color: #0284c7 !important;
  }
  .gradio-container .ocean-hero-card {
    background: linear-gradient(145deg, #031524 0%, #072942 55%, #0a4864 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.28) !important;
    border-radius: 18px;
    padding: 24px 28px;
    color: #ffffff !important;
    box-shadow: 0 18px 42px rgba(4, 24, 42, 0.20);
    margin-bottom: 14px;
  }
  .gradio-container .ocean-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #38bdf8 !important;
    margin-bottom: 6px;
  }
  .gradio-container .ocean-hero-card h1.ocean-hero-title,
  .gradio-container .ocean-hero-title {
    margin: 0 0 8px 0;
    font-size: 1.55rem;
    font-weight: 750;
    line-height: 1.25;
    color: #ffffff !important;
  }
  .gradio-container .ocean-hero-card p.ocean-hero-sub,
  .gradio-container .ocean-hero-sub {
    margin: 0 0 14px 0;
    font-size: 0.92rem;
    color: #bae6fd !important;
  }
  .gradio-container .ocean-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(16, 185, 129, 0.16) !important;
    border: 1px solid rgba(16, 185, 129, 0.45) !important;
    color: #6ee7b7 !important;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 999px;
  }
  .ocean-stages-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 12px;
  }
  .ocean-stage-card {
    background: #ffffff;
    border: 1px solid #d6e4f0;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 2px 8px rgba(15, 37, 55, 0.04);
  }
  .ocean-stage-num {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #0b6e87;
    margin-bottom: 3px;
  }
  .ocean-stage-name {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f2537;
    margin-bottom: 3px;
  }
  .ocean-stage-desc {
    font-size: 0.78rem;
    color: #526a80;
    line-height: 1.35;
  }
</style>

<div class="ocean-hero-card">
  <div class="ocean-eyebrow">&#9670; Autonomous Marine Perception Lab</div>
  <h1 class="ocean-hero-title">Physics Informed Restoration and Residual Super-Resolution for Underwater Object Detection</h1>
  <p class="ocean-hero-sub">UDCP Optical Transmission &middot; Enhanced DnCNN (RDB + CBAM) &middot; 2&times; PixelShuffle SR &middot; Adapted YOLOv8n</p>
  <span class="ocean-status-pill">&#9679; ZEROGPU READY &middot; CUDA</span>
</div>

<div class="ocean-stages-grid">
  <div class="ocean-stage-card">
    <div class="ocean-stage-num">STAGE 01</div>
    <div class="ocean-stage-name">UDCP Physics Map</div>
    <div class="ocean-stage-desc">Green-blue dark channel transmission T(x) with guided edge filtering.</div>
  </div>
  <div class="ocean-stage-card">
    <div class="ocean-stage-num">STAGE 02</div>
    <div class="ocean-stage-name">Enhanced DnCNN</div>
    <div class="ocean-stage-desc">4-channel [R,G,B,T] backbone with RDB + CBAM attention blocks.</div>
  </div>
  <div class="ocean-stage-card">
    <div class="ocean-stage-num">STAGE 03</div>
    <div class="ocean-stage-name">2&times; PixelShuffle SR</div>
    <div class="ocean-stage-desc">Zero-initialized residual sub-pixel upscaling over bilinear skip.</div>
  </div>
  <div class="ocean-stage-card">
    <div class="ocean-stage-num">STAGE 04</div>
    <div class="ocean-stage-name">Adapted YOLOv8n</div>
    <div class="ocean-stage-desc">10-class RUOD marine detector with confidence feedback loop.</div>
  </div>
</div>
"""

with gr.Blocks(title="Underwater Object Detection") as demo:
    gr.HTML(OCEAN_HEADER_HTML)

    with gr.Tabs():
        with gr.Tab("Image Inspection"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="numpy", label="1. Raw Underwater Input")
                    with gr.Row():
                        btn_s1 = gr.Button("Sample: Divers (010243)", size="sm")
                        btn_s2 = gr.Button("Sample: Reef (009074)", size="sm")
                    with gr.Row():
                        btn_s3 = gr.Button("Sample: Marine (000050)", size="sm")
                        btn_s4 = gr.Button("Sample: Benthic (002121)", size="sm")
                with gr.Column(scale=1):
                    use_sr_img = gr.Checkbox(value=False, label="Enable 2x Residual PixelShuffle Super-Resolution")
                    conf_img = gr.Slider(minimum=0.10, maximum=0.90, value=0.30, step=0.05, label="Confidence Threshold")
                    run_img_btn = gr.Button("Enhance & Detect (ZeroGPU)", variant="primary")
                    metrics_md = gr.Markdown("Select a sample or upload an underwater image, then click **Enhance & Detect**.")

            with gr.Row():
                udcp_out = gr.Image(type="numpy", label="2. UDCP Transmission Physics Map T(x)")
                det_out = gr.Image(type="numpy", label="3. Restored + Optional 2x SR + Detections")

            det_table = gr.Dataframe(
                headers=["Marine Class", "Confidence", "Bounding Box [xmin, ymin, xmax, ymax]"],
                datatype=["str", "str", "str"],
                label="Detected Marine Targets",
                interactive=False,
            )

            btn_s1.click(fn=lambda: load_sample_image("010243.jpg"), outputs=in_img)
            btn_s2.click(fn=lambda: load_sample_image("009074.jpg"), outputs=in_img)
            btn_s3.click(fn=lambda: load_sample_image("000050.jpg"), outputs=in_img)
            btn_s4.click(fn=lambda: load_sample_image("002121.jpg"), outputs=in_img)
            run_img_btn.click(
                fn=run_image_inference,
                inputs=[in_img, use_sr_img, conf_img],
                outputs=[udcp_out, det_out, metrics_md, det_table],
            )

        with gr.Tab("Video Clip Processing"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_vid = gr.Video(label="Upload Underwater Video Clip (.mp4 / .mov / .webm)")
                    use_sr_vid = gr.Checkbox(value=False, label="Enable 2x Super-Resolution (Slower)")
                    conf_vid = gr.Slider(minimum=0.10, maximum=0.90, value=0.30, step=0.05, label="Confidence Threshold")
                    max_frames_vid = gr.Slider(minimum=5, maximum=90, value=30, step=5, label="Max Frames to Process")
                    run_vid_btn = gr.Button("Process Video Clip (ZeroGPU)", variant="primary")
                with gr.Column(scale=1):
                    out_vid = gr.Video(label="Restored & Annotated Video Output")
                    vid_md = gr.Markdown("Upload an underwater video clip and click **Process Video Clip**.")

            run_vid_btn.click(
                fn=run_video_inference,
                inputs=[in_vid, use_sr_vid, conf_vid, max_frames_vid],
                outputs=[out_vid, vid_md],
            )


if __name__ == "__main__":
    demo.queue().launch(ssr_mode=False)
