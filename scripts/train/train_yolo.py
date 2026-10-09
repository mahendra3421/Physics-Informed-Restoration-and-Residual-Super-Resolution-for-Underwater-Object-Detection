import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

def train_yolo(dataset_yaml, epochs=3, imgsz=320, batch=4, device="cpu", name="yolo_ruod"):
    yaml_path = Path(dataset_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset config YAML not found at {yaml_path}")
        
    print(f"[yolo] Fine-tuning YOLOv8n on {yaml_path.name} | device={device} | epochs={epochs}")
    model = YOLO("yolov8n.pt")
    
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "yolo_train"),
        name=name,
        verbose=True
    )
    
    print(f"[yolo] Fine-tuning complete. Checkpoint saved under outputs/yolo_train/{name}")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_yaml", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "ruod" / "ruod_dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    
    train_yolo(args.data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
