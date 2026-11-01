import os
import sys
import time
from pathlib import Path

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
    print("[1/3] Initializing FastAPI App & Loading Neural Networks...")
    load_models()
    client = TestClient(app)
    
    # 2. Test /health endpoint
    print("\n[2/3] Testing GET /health endpoint...")
    t0 = time.time()
    resp_health = client.get("/health")
    t_health = time.time() - t0
    
    print(f"      • HTTP Status: {resp_health.status_code}")
    print(f"      • Response Body: {resp_health.json()}")
    print(f"      • Health Check Latency: {t_health*1000:.2f} ms")
    assert resp_health.status_code == 200, "Health check failed!"
    assert resp_health.json().get("models_loaded") is True, "Models not reported as loaded!"
    print("      ✓ /health PASSED")

    # 3. Test /enhance-and-detect endpoint with a real ocean image
    test_img_path = PROJECT_ROOT / "data" / "processed" / "ruod" / "images" / "test" / "010243.jpg"
    if not test_img_path.exists():
        test_img_path = list((PROJECT_ROOT / "data" / "processed" / "ruod" / "images" / "test").glob("*.jpg"))[0]
        
    print(f"\n[3/3] Testing POST /enhance-and-detect with Real RUOD Image: {test_img_path.name}...")
    
    with open(test_img_path, "rb") as f:
        img_bytes = f.read()
        
    t0 = time.time()
    resp_detect = client.post(
        "/enhance-and-detect",
        files={"file": (test_img_path.name, img_bytes, "image/jpeg")},
        data={"use_sr": "true"}
    )
    t_api = time.time() - t0
    
    print(f"      • HTTP Status: {resp_detect.status_code}")
    assert resp_detect.status_code == 200, f"Inference failed with status {resp_detect.status_code}"
    
    data = resp_detect.json()
    status = data.get("status")
    latency_sec = data.get("latency_seconds")
    retries = data.get("retries_used")
    num_detections = data.get("detections_count")
    detections = data.get("detections", [])
    b64_img = data.get("enhanced_image_base64", "")
    
    print(f"      • Pipeline Status: {status}")
    print(f"      • Model Execution Latency: {latency_sec} s")
    print(f"      • Total End-to-End Latency: {t_api:.3f} s")
    print(f"      • Feedback Retries Used: {retries}")
    print(f"      • Detections Found ({num_detections}):")
    for d in detections:
        print(f"         - Class: {d['class_name']} ({d['confidence']*100:.1f}%) | Bounding Box: {d['bbox']}")
    print(f"      • Restored Image Payload: Base64 Data URI length = {len(b64_img)} chars")
    assert len(b64_img) > 1000, "Base64 image payload missing or empty!"
    print("      ✓ /enhance-and-detect PASSED")
    
    print("\n" + "=" * 80)
    print("               🎉 ALL SYSTEM COMPONENTS FUNCTIONING 100% OPERATIONAL")
    print("=" * 80)

if __name__ == "__main__":
    run_system_verification()
