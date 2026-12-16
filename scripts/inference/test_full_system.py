import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from app.backend.main import app, load_models


def run_system_verification():
    print("=" * 80)
    print("        END-TO-END SYSTEM VERIFICATION: FASTAPI BACKEND & AI PIPELINE")
    print("=" * 80)

    # 1. Initialize and load models
    print("[1/5] Initializing FastAPI App & Loading Neural Networks...")
    load_models()
    client = TestClient(app)

    # 2. Test /health endpoint
    print("\n[2/5] Testing GET /health endpoint...")
    t0 = time.time()
    resp_health = client.get("/health")
    t_health = time.time() - t0
    print(f"      • HTTP Status: {resp_health.status_code} ({t_health*1000:.2f} ms)")
    print(f"      • Response Body: {resp_health.json()}")
    assert resp_health.status_code == 200, "Health check failed!"
    assert resp_health.json().get("models_loaded") is True, "Models not reported as loaded!"
    print("      ✓ /health PASSED")

    # 3. Test /model-info & /sample-images
    print("\n[3/5] Testing GET /model-info and /sample-images...")
    resp_info = client.get("/model-info")
    resp_samples = client.get("/sample-images")
    assert resp_info.status_code == 200 and len(resp_info.json().get("classes", [])) == 10
    assert resp_samples.status_code == 200 and len(resp_samples.json().get("samples", [])) > 0
    print(f"      • Classes ({len(resp_info.json()['classes'])}): {resp_info.json()['classes']}")
    print(f"      • Built-in Samples: {resp_samples.json()['samples']}")
    print("      ✓ /model-info & /sample-images PASSED")

    # 4. Test /enhance-and-detect endpoint with a real ocean image
    sample_dir = PROJECT_ROOT / "app" / "backend" / "samples"
    if not sample_dir.exists():
        sample_dir = PROJECT_ROOT / "data" / "processed" / "ruod" / "images" / "test"
    test_img_path = sample_dir / "010243.jpg"
    if not test_img_path.exists():
        test_img_path = list(sample_dir.glob("*.jpg"))[0]

    print(f"\n[4/5] Testing POST /enhance-and-detect with Real RUOD Image: {test_img_path.name}...")
    with open(test_img_path, "rb") as f:
        img_bytes = f.read()

    t0 = time.time()
    resp_detect = client.post(
        "/enhance-and-detect",
        files={"file": (test_img_path.name, img_bytes, "image/jpeg")},
        data={"use_sr": "true", "conf_threshold": "0.25"},
    )
    t_api = time.time() - t0
    assert resp_detect.status_code == 200, f"Inference failed with status {resp_detect.status_code}"

    data = resp_detect.json()
    print(f"      • Device: {data.get('device')} | Resolution: {data.get('input_resolution')} -> {data.get('output_resolution')}")
    print(f"      • Model Latency: {data.get('latency_seconds')} s | Total API Latency: {t_api:.3f} s")
    print(f"      • Stage Breakdown (ms): {data.get('stage_timings_ms')}")
    print(f"      • Quality Metrics: {data.get('quality_metrics')}")
    print(f"      • Feedback Retries Used: {data.get('retries_used')}")
    print(f"      • Detections Found ({data.get('detections_count')}):")
    for d in data.get("detections", []):
        print(f"         - {d['class_name']} ({d['confidence']*100:.1f}%) | BBox: {d['bbox']}")
    assert len(data.get("enhanced_image_base64", "")) > 1000, "Enhanced image missing!"
    assert len(data.get("transmission_map_base64", "")) > 500, "UDCP map missing!"
    print("      ✓ /enhance-and-detect PASSED")

    # 5. Test /enhance-video endpoint with a short synthesized test clip from real RUOD frames
    print("\n[5/5] Testing POST /enhance-video with 6-frame underwater clip...")
    tmp_vid = PROJECT_ROOT / "outputs" / "test_clip.mp4"
    tmp_vid.parent.mkdir(parents=True, exist_ok=True)
    src_bgr = cv2.resize(cv2.imread(str(test_img_path)), (320, 240))
    vw = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(6):
        vw.write(src_bgr)
    vw.release()

    with open(tmp_vid, "rb") as vf:
        resp_vid = client.post(
            "/enhance-video",
            files={"file": ("test_clip.mp4", vf.read(), "video/mp4")},
            data={"use_sr": "false", "conf_threshold": "0.25", "max_frames": "3", "frame_stride": "2"},
        )
    tmp_vid.unlink(missing_ok=True)
    assert resp_vid.status_code == 200, f"Video endpoint failed: {resp_vid.text}"
    vdata = resp_vid.json()
    print(f"      • Frames Processed: {vdata.get('frames_processed')} | Latency: {vdata.get('latency_seconds')}s")
    print(f"      • Cumulative Detections: {vdata.get('class_detection_counts')}")
    assert len(vdata.get("video_base64", "")) > 1000, "Video base64 output missing!"
    print("      ✓ /enhance-video PASSED")

    print("\n" + "=" * 80)
    print("               ALL SYSTEM COMPONENTS VERIFIED & 100% OPERATIONAL")
    print("=" * 80)


if __name__ == "__main__":
    run_system_verification()
