import io
import sys
import base64
import time
import cv2
import numpy as np
import torch
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from models.denoising.sr_head import SRHead
from scripts.inference.pipeline import enhance_and_detect
from ultralytics import YOLO

app = FastAPI(title="Underwater Object Detection API", version="1.0.0")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model pointers
device = "cpu"
enhance_model = None
sr_head = None
yolo_model = None

@app.on_event("startup")
def load_models():
    global enhance_model, sr_head, yolo_model
    print("[api] Loading PyTorch & YOLOv8 models into memory...")
    
    # 1. Load Enhanced DnCNN
    enhance_model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / "enhanced_dncnn_best.pt"
    if ckpt_path.exists():
        enhance_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"[api] Loaded Enhanced DnCNN checkpoint from {ckpt_path}")
    enhance_model.eval()
    
    # 2. Load 2x Residual PixelShuffle SR Head
    sr_head = SRHead(channels=3, upscale_factor=2, features=64).to(device)
    sr_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "sr_head_best.pt"
    if sr_ckpt.exists():
        sr_head.load_state_dict(torch.load(sr_ckpt, map_location=device))
        print(f"[api] Loaded SRHead checkpoint from {sr_ckpt}")
    sr_head.eval()
    
    # 3. Load YOLOv8 (Prioritize fine-tuned underwater detector)
    uw_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "yolov8_underwater.pt"
    if uw_ckpt.exists():
        yolo_model = YOLO(str(uw_ckpt))
        print(f"[api] Loaded fine-tuned underwater detector: {uw_ckpt.name} ({len(yolo_model.names)} marine classes)")
    else:
        yolo_model = YOLO("yolov8n.pt")
        print("[api] Loaded generic YOLOv8n detector successfully.")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": enhance_model is not None and sr_head is not None and yolo_model is not None
    }

@app.post("/enhance-and-detect")
async def process_image_endpoint(file: UploadFile = File(...), use_sr: bool = True):
    t0 = time.time()
    contents = await file.read()
    
    # Decode image bytes to OpenCV BGR -> RGB
    nparr = np.frombuffer(contents, np.uint8)
    bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        return JSONResponse({"error": "Invalid image file"}, status_code=400)
        
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    
    # Run end-to-end inference pipeline
    restored_rgb, results, retries = enhance_and_detect(
        rgb_img,
        enhance_model,
        yolo_model,
        sr_model=sr_head if use_sr else None,
        use_sr=use_sr,
        threshold=0.45,
        max_retries=2,
        device=device
    )
    
    t1 = time.time()
    latency_sec = round(t1 - t0, 4)
    
    # Process detections & draw bounding boxes on restored image
    restored_bgr = (cv2.cvtColor((restored_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    detections = []
    
    if hasattr(results, 'boxes') and results.boxes is not None:
        boxes = results.boxes
        names = results.names
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()  # [xmin, ymin, xmax, ymax]
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            class_name = names.get(cls_id, str(cls_id))
            
            detections.append({
                "bbox": [round(v, 2) for v in xyxy],
                "confidence": round(conf, 4),
                "class_id": cls_id,
                "class_name": class_name
            })
            
            # Draw box on BGR image
            cv2.rectangle(restored_bgr, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
            cv2.putText(
                restored_bgr, f"{class_name} {conf:.2f}", (int(xyxy[0]), max(int(xyxy[1]) - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
            
    # Encode output restored image to Base64 PNG
    _, buffer = cv2.imencode('.png', restored_bgr)
    b64_image = base64.b64encode(buffer).decode('utf-8')
    data_uri = f"data:image/png;base64,{b64_image}"
    
    return JSONResponse({
        "status": "success",
        "latency_seconds": latency_sec,
        "retries_used": retries,
        "detections_count": len(detections),
        "detections": detections,
        "enhanced_image_base64": data_uri
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
