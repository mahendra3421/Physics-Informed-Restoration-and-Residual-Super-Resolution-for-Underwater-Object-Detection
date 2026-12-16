import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from models.denoising.sr_head import SRHead
from scripts.data.udcp import get_transmission_map
from scripts.eval.uw_metrics import compute_uciqe, compute_uiqm
from scripts.inference.pipeline import enhance_and_detect
from ultralytics import YOLO

app = FastAPI(title="Underwater Object Detection API", version="2.0.0")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _detect_device():
    if os.environ.get("SPACES_ZERO_GPU") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


device = _detect_device()
enhance_model = None
sr_head = None
yolo_model = None
loaded_checkpoints = {}


@app.on_event("startup")
def load_models():
    global enhance_model, sr_head, yolo_model, loaded_checkpoints
    print(f"[api] Loading PyTorch & YOLOv8 models on device: {device.upper()}...")

    # 1. Load Enhanced DnCNN
    enhance_model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / "enhanced_dncnn_best.pt"
    if ckpt_path.exists():
        enhance_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        loaded_checkpoints["enhanced_dncnn"] = ckpt_path.name
        print(f"[api] Loaded Enhanced DnCNN checkpoint from {ckpt_path.name}")
    enhance_model.eval()

    # 2. Load 2x Residual PixelShuffle SR Head
    sr_head = SRHead(channels=3, upscale_factor=2, features=64).to(device)
    sr_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "sr_head_best.pt"
    if sr_ckpt.exists():
        sr_head.load_state_dict(torch.load(sr_ckpt, map_location=device))
        loaded_checkpoints["sr_head"] = sr_ckpt.name
        print(f"[api] Loaded SRHead checkpoint from {sr_ckpt.name}")
    sr_head.eval()

    # 3. Load YOLOv8 (Prioritize fine-tuned underwater detector)
    uw_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "yolov8_underwater.pt"
    if uw_ckpt.exists():
        yolo_model = YOLO(str(uw_ckpt))
        loaded_checkpoints["yolo"] = uw_ckpt.name
        print(f"[api] Loaded fine-tuned underwater detector: {uw_ckpt.name} ({len(yolo_model.names)} marine classes)")
    else:
        yolo_model = YOLO("yolov8n.pt")
        loaded_checkpoints["yolo"] = "yolov8n.pt"
        print("[api] Loaded generic YOLOv8n detector.")


def _ensure_models_loaded():
    if enhance_model is None or sr_head is None or yolo_model is None:
        load_models()


def _annotate_detections(rgb_img, results):
    bgr = cv2.cvtColor((np.clip(rgb_img, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    detections = []
    if hasattr(results, "boxes") and results.boxes is not None:
        names = results.names
        for box in results.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            class_name = names.get(cls_id, str(cls_id))
            detections.append({
                "bbox": [round(v, 2) for v in xyxy],
                "confidence": round(conf, 4),
                "class_id": cls_id,
                "class_name": class_name,
            })
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 140), 2)
            label = f"{class_name} {conf * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(bgr, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), (0, 255, 140), -1)
            cv2.putText(
                bgr, label, (x1 + 3, max(y1 - 5, th + 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 25, 20), 2,
            )
    return bgr, detections


def _encode_png_b64(bgr_img):
    _, buffer = cv2.imencode(".png", bgr_img)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"


def _run_image_pipeline(bgr_img, use_sr=True, conf_threshold=0.25, feedback_threshold=0.45):
    _ensure_models_loaded()
    t0 = time.time()

    # Cap extreme image dimensions so CPU/MPS interactive inference stays responsive
    orig_h, orig_w = bgr_img.shape[:2]
    max_side = 768
    if max(orig_h, orig_w) > max_side:
        scale = max_side / float(max(orig_h, orig_w))
        bgr_img = cv2.resize(bgr_img, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)

    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    raw_uiqm = compute_uiqm(rgb_img)
    raw_uciqe = compute_uciqe(rgb_img)

    t_map = get_transmission_map(rgb_img)
    t_map_color = cv2.applyColorMap((t_map * 255).astype(np.uint8), cv2.COLORMAP_OCEAN)

    restored_rgb, results, retries, stage_timings = enhance_and_detect(
        rgb_img,
        enhance_model,
        yolo_model,
        sr_model=sr_head if use_sr else None,
        use_sr=use_sr,
        threshold=feedback_threshold,
        yolo_conf=conf_threshold,
        max_retries=2,
        device=device,
        return_timings=True,
    )

    in_h, in_w = rgb_img.shape[:2]
    out_h, out_w = restored_rgb.shape[:2]
    # Evaluate UIQM at matching spatial scale so 8x8 gradient blocks compare identical physical patches
    restored_eval = (
        cv2.resize(restored_rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
        if (out_h != in_h or out_w != in_w)
        else restored_rgb
    )
    enh_uiqm = compute_uiqm(restored_eval)
    enh_uciqe = compute_uciqe(restored_rgb)
    restored_bgr, detections = _annotate_detections(restored_rgb, results)

    latency_sec = round(time.time() - t0, 4)

    return {
        "status": "success",
        "device": device,
        "latency_seconds": latency_sec,
        "stage_timings_ms": stage_timings,
        "retries_used": retries,
        "use_sr": use_sr,
        "conf_threshold": conf_threshold,
        "input_resolution": f"{in_w}x{in_h}",
        "output_resolution": f"{out_w}x{out_h}",
        "quality_metrics": {
            "raw_uiqm": round(raw_uiqm, 3),
            "enhanced_uiqm": round(enh_uiqm, 3),
            "uiqm_gain_pct": round(((enh_uiqm - raw_uiqm) / (abs(raw_uiqm) + 1e-6)) * 100.0, 1),
            "raw_uciqe": round(raw_uciqe, 4),
            "enhanced_uciqe": round(enh_uciqe, 4),
        },
        "detections_count": len(detections),
        "detections": detections,
        "enhanced_image_base64": _encode_png_b64(restored_bgr),
        "transmission_map_base64": _encode_png_b64(t_map_color),
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": device,
        "models_loaded": enhance_model is not None and sr_head is not None and yolo_model is not None,
        "checkpoints": loaded_checkpoints,
    }


@app.get("/model-info")
def model_info():
    _ensure_models_loaded()
    return {
        "device": device,
        "checkpoints": loaded_checkpoints,
        "classes": list(yolo_model.names.values()) if hasattr(yolo_model, "names") else [],
        "recommended_high_precision_threshold": 0.70,
    }


def _get_sample_dir():
    bundled = PROJECT_ROOT / "app" / "backend" / "samples"
    if bundled.exists() and any(bundled.glob("*.jpg")):
        return bundled
    return PROJECT_ROOT / "data" / "processed" / "ruod" / "images" / "test"


@app.get("/sample-images")
def list_sample_images():
    sample_dir = _get_sample_dir()
    preferred = ["010243.jpg", "009074.jpg", "000050.jpg", "002121.jpg"]
    available = [name for name in preferred if (sample_dir / name).exists()]
    if not available and sample_dir.exists():
        available = [p.name for p in sorted(sample_dir.glob("*.jpg"))[:6]]
    return {"samples": available}


@app.post("/sample-test")
def test_sample_image(
    sample_name: str = Form("010243.jpg"),
    use_sr: bool = Form(True),
    conf_threshold: float = Form(0.25),
):
    sample_path = _get_sample_dir() / Path(sample_name).name
    if not sample_path.exists():
        return JSONResponse({"error": f"Sample image '{sample_name}' not found"}, status_code=404)

    bgr_img = cv2.imread(str(sample_path))
    if bgr_img is None:
        return JSONResponse({"error": "Could not decode sample image"}, status_code=500)

    payload = _run_image_pipeline(bgr_img, use_sr=use_sr, conf_threshold=conf_threshold)
    payload["original_image_base64"] = _encode_png_b64(bgr_img)
    payload["sample_name"] = sample_path.name
    return JSONResponse(payload)


@app.post("/enhance-and-detect")
async def process_image_endpoint(
    file: UploadFile = File(...),
    use_sr: bool = Form(True),
    conf_threshold: float = Form(0.25),
    feedback_threshold: float = Form(0.45),
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        return JSONResponse({"error": "Invalid image file"}, status_code=400)

    payload = _run_image_pipeline(
        bgr_img,
        use_sr=use_sr,
        conf_threshold=conf_threshold,
        feedback_threshold=feedback_threshold,
    )
    return JSONResponse(payload)


def _run_video_pipeline(
    video_path: Path,
    use_sr: bool = False,
    conf_threshold: float = 0.30,
    max_frames: int = 45,
    frame_stride: int = 2,
    out_video_path: Path | None = None,
):
    """Process a video file through restoration, optional SR, and YOLOv8 detection."""
    _ensure_models_loaded()
    t0 = time.time()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        raw_out_path = tmp_path / "raw_out.mp4"
        web_out_path = tmp_path / "web_out.mp4"

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video file")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not (1.0 <= fps <= 120.0):
            fps = 24.0
        out_fps = max(fps / max(frame_stride, 1), 5.0)
        writer = None
        codec_used = "avc1"
        out_res = ""
        processed_frames = 0
        frame_idx = 0
        class_counts = {}
        annotated_frames_b64 = []

        while processed_frames < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % max(frame_stride, 1) != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            h, w = frame_bgr.shape[:2]
            if max(h, w) > 480:
                scale = 480.0 / float(max(h, w))
                frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            restored_rgb, results, _ = enhance_and_detect(
                rgb,
                enhance_model,
                yolo_model,
                sr_model=sr_head if use_sr else None,
                use_sr=use_sr,
                threshold=0.45,
                yolo_conf=conf_threshold,
                max_retries=1,
                device=device,
            )
            annotated_bgr, dets = _annotate_detections(restored_rgb, results)
            for d in dets:
                cname = d["class_name"]
                class_counts[cname] = class_counts.get(cname, 0) + 1

            ah, aw = annotated_bgr.shape[:2]
            ew, eh = (aw // 2) * 2, (ah // 2) * 2
            if ew != aw or eh != ah:
                annotated_bgr = cv2.resize(annotated_bgr, (ew, eh), interpolation=cv2.INTER_AREA)

            if writer is None:
                out_res = f"{ew}x{eh}"
                for candidate in ("avc1", "mp4v"):
                    fourcc = cv2.VideoWriter_fourcc(*candidate)
                    w_try = cv2.VideoWriter(str(raw_out_path), fourcc, out_fps, (ew, eh))
                    if w_try.isOpened():
                        writer = w_try
                        codec_used = candidate
                        break
                    w_try.release()
                if writer is None:
                    cap.release()
                    raise RuntimeError("Failed to initialize video encoder")

            writer.write(annotated_bgr)
            if len(annotated_frames_b64) < 6:
                annotated_frames_b64.append(_encode_png_b64(annotated_bgr))
            elif processed_frames % max(1, max_frames // 6) == 0 and len(annotated_frames_b64) < 8:
                annotated_frames_b64.append(_encode_png_b64(annotated_bgr))
            processed_frames += 1

        cap.release()
        if writer is not None:
            writer.release()

        if processed_frames == 0 or not raw_out_path.exists() or raw_out_path.stat().st_size == 0:
            raise ValueError("No readable video frames found in file")

        final_video_path = raw_out_path
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and codec_used != "avc1":
            cmd = [
                ffmpeg_bin, "-y", "-i", str(raw_out_path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(web_out_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode == 0 and web_out_path.exists():
                final_video_path = web_out_path
                codec_used = "h264"

        video_bytes = final_video_path.read_bytes()
        if out_video_path is not None:
            Path(out_video_path).write_bytes(video_bytes)

    return {
        "status": "success",
        "device": device,
        "codec": codec_used,
        "output_resolution": out_res,
        "output_fps": round(out_fps, 1),
        "frames_processed": processed_frames,
        "latency_seconds": round(time.time() - t0, 3),
        "class_detection_counts": class_counts,
        "sample_keyframes_base64": annotated_frames_b64[:6],
    }, video_bytes


@app.post("/enhance-video")
async def process_video_endpoint(
    file: UploadFile = File(...),
    use_sr: bool = Form(False),
    conf_threshold: float = Form(0.30),
    max_frames: int = Form(45),
    frame_stride: int = Form(2),
):
    suffix = (Path(file.filename or "clip.mp4").suffix or ".mp4").lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".gif"}:
        return JSONResponse(
            {"error": "Static image detected. Please switch to 'Image Inspection' or upload a video file (.mp4, .mov, .webm, .avi)."},
            status_code=400,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        in_path.write_bytes(await file.read())
        try:
            payload, video_bytes = _run_video_pipeline(
                in_path,
                use_sr=use_sr,
                conf_threshold=conf_threshold,
                max_frames=max_frames,
                frame_stride=frame_stride,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    payload["video_base64"] = f"data:video/mp4;base64,{base64.b64encode(video_bytes).decode('utf-8')}"
    return JSONResponse(payload)


FRONTEND_BUILD_DIR = PROJECT_ROOT / "app" / "frontend" / "build"


def mount_frontend_spa(target_app: FastAPI = app):
    """Mount compiled React static assets and SPA catch-all after API/Gradio routes."""
    if getattr(target_app.state, "_frontend_mounted", False):
        return
    if FRONTEND_BUILD_DIR.exists() and (FRONTEND_BUILD_DIR / "index.html").exists():
        static_dir = FRONTEND_BUILD_DIR / "static"
        if static_dir.exists():
            target_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @target_app.get("/")
        def serve_frontend_root():
            return FileResponse(str(FRONTEND_BUILD_DIR / "index.html"))

        @target_app.get("/{full_path:path}")
        def serve_frontend_spa(full_path: str):
            candidate = FRONTEND_BUILD_DIR / full_path
            if candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_BUILD_DIR / "index.html"))

        target_app.state._frontend_mounted = True


if os.environ.get("DEFER_FRONTEND_MOUNT") != "1":
    mount_frontend_spa(app)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
