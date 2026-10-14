import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sample_img_path = PROJECT_ROOT / "data" / "processed" / "tiny_dataset" / "degraded" / "sample_0000.png"

if not sample_img_path.exists():
    print(f"Sample image not found at {sample_img_path}")
    exit(1)

url = "http://127.0.0.1:8000/enhance-and-detect"
print(f"[client] Sending POST request with image {sample_img_path.name} to {url}...")

with open(sample_img_path, "rb") as f:
    files = {"file": ("sample_0000.png", f, "image/png")}
    response = requests.post(url, files=files)

print(f"[client] Server Status Code: {response.status_code}")
if response.status_code == 200:
    data = response.json()
    print("=== API Response Success ===")
    print(f"Status: {data.get('status')}")
    print(f"Latency: {data.get('latency_seconds')} seconds")
    print(f"Retries Used: {data.get('retries_used')}")
    print(f"Detections Count: {data.get('detections_count')}")
    print(f"Base64 Image String Length: {len(data.get('enhanced_image_base64', ''))} chars")
else:
    print(f"Error: {response.text}")
