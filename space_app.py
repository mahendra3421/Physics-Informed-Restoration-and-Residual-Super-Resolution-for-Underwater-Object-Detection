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
<div style="background: linear-gradient(135deg, #06283D 0%, #0A4D68 55%, #088395 100%);
            padding: 22px 26px; border-radius: 14px; color: #F0F9FF; margin-bottom: 12px;
            box-shadow: 0 8px 24px rgba(6, 40, 61, 0.25);">
  <h1 style="margin: 0 0 6px 0; font-size: 1.55rem; font-weight: 700; color: #FFFFFF;">
    🌊 Physics-Informed Restoration &amp; Residual Super-Resolution for Underwater Object Detection
  </h1>
  <p style="margin: 0; font-size: 0.95rem; opacity: 0.92; color: #E0F2FE;">
    4-Channel UDCP Physics Prior [R, G, B, T(x)] &rarr; Enhanced DnCNN (RDB + CBAM) &rarr;
    2&times; Residual PixelShuffle SR &rarr; Domain-Adapted 10-Class YOLOv8n
  </p>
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
