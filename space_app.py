"""Hugging Face Spaces entry point (Gradio SDK, ZeroGPU / CPU compatible).

Runs Uvicorn on 0.0.0.0:7860 serving:
  - /           : Interactive 3D Ocean React dashboard (from app/frontend/build)
  - /enhance-*  : FastAPI REST inference endpoints
  - /gradio     : Gradio UI backed by ZeroGPU (@spaces.GPU)
"""

import base64
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("DEFER_FRONTEND_MOUNT", "1")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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

import app.backend.main as backend_main  # noqa: E402

try:
    import cv2
    import gradio as gr
    import numpy as np
    import torch
    from PIL import Image

    @spaces.GPU
    def gradio_detect(image_rgb, use_sr: bool, conf_threshold: float):
        """Run restoration + YOLOv8 pipeline inside a ZeroGPU-accelerated worker."""
        if image_rgb is None:
            return None, "Please upload an underwater image."

        backend_main._ensure_models_loaded()
        if torch.cuda.is_available() and backend_main.device != "cuda":
            backend_main.device = "cuda"
            backend_main.enhance_model = backend_main.enhance_model.to("cuda")
            backend_main.sr_head = backend_main.sr_head.to("cuda")

        bgr_img = cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)
        res = backend_main._run_image_pipeline(
            bgr_img=bgr_img,
            use_sr=use_sr,
            conf_threshold=float(conf_threshold),
        )
        b64_payload = res["enhanced_image_base64"].split(",", 1)[1]
        out_img = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_payload))))

        detections = res.get("detections", [])
        lines = [
            f"Device: {res.get('device', 'cpu').upper()} | Detections: {len(detections)} | "
            f"Retries: {res.get('retries_used', 0)} | Latency: {res.get('latency_seconds', 0):.2f}s | "
            f"Resolution: {res.get('output_resolution', '')}",
            "",
        ]
        for d in detections:
            lines.append(f"- {d['class_name']}: {d['confidence'] * 100:.1f}%")
        return out_img, "\n".join(lines)

    with gr.Blocks(title="Underwater Object Detection") as demo:
        gr.Markdown(
            "## Physics-Informed Restoration & Residual Super-Resolution for Underwater Object Detection\n"
            "Open `/` for the full interactive 3D Ocean dashboard, or run GPU-accelerated inference below."
        )
        with gr.Row():
            with gr.Column():
                in_img = gr.Image(type="numpy", label="Raw Underwater Input")
                use_sr = gr.Checkbox(value=False, label="Enable 2x PixelShuffle Super-Resolution")
                conf = gr.Slider(minimum=0.1, maximum=0.9, value=0.3, step=0.05, label="Confidence Threshold")
                run_btn = gr.Button("Enhance & Detect", variant="primary")
            with gr.Column():
                out_img = gr.Image(type="numpy", label="Restored & Detected Output")
                out_text = gr.Textbox(label="Detection Summary", lines=8)

        run_btn.click(fn=gradio_detect, inputs=[in_img, use_sr, conf], outputs=[out_img, out_text])

    app = gr.mount_gradio_app(backend_main.app, demo, path="/gradio")
except ImportError:
    @spaces.GPU
    def _zerogpu_probe():
        return None

    app = backend_main.app

backend_main.mount_frontend_spa(app)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
