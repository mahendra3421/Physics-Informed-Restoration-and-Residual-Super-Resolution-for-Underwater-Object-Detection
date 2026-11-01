import os
import sys
import argparse
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

def get_best_device():
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def train_yolo(
    dataset_yaml,
    model_name="yolov8s.pt",
    epochs=50,
    imgsz=640,
    batch=16,
    device=None,
    name="yolo_ruod_sota",
    lr0=0.01,
    patience=15
):
    yaml_path = Path(dataset_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset config YAML not found at {yaml_path}")
        
    if device is None:
        device = get_best_device()
        
    print(f"\n[yolo] ================================================================")
    print(f"[yolo] Initializing High-Accuracy RUOD Underwater Detector Training")
    print(f"[yolo] Base Architecture : {model_name}")
    print(f"[yolo] Dataset Config    : {yaml_path.resolve()}")
    print(f"[yolo] Input Resolution : {imgsz}x{imgsz}")
    print(f"[yolo] Target Epochs    : {epochs} (patience={patience})")
    print(f"[yolo] Batch Size       : {batch}")
    print(f"[yolo] Target Device    : {device.upper()}")
    print(f"[yolo] ================================================================\n")

    model = YOLO(model_name)
    
    # Train with competitive underwater augmentations for maximum mAP
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "yolo_train"),
        name=name,
        patience=patience,
        save=True,
        save_period=5,
        cos_lr=True,
        lr0=lr0,
        lrf=0.01,
        # Underwater robust augmentations
        hsv_h=0.015,   # Hue adjustments for variable water tint
        hsv_s=0.7,     # Saturation adjustment for murky attenuation
        hsv_v=0.4,     # Value/brightness adjustment for light absorption
        fliplr=0.5,    # Horizontal flip
        mosaic=1.0,    # Mosaic multi-scale augmentation
        mixup=0.15,    # Mixup to avoid overfitting on dense benthic clusters
        verbose=True
    )
    
    print(f"[yolo] Training complete. Results saved under outputs/yolo_train/{name}")
    
    # Copy best weights to canonical checkpoint location
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = PROJECT_ROOT / "outputs" / "yolo_train" / name / "weights" / "best.pt"
    if best_pt.exists():
        import shutil
        shutil.copy(best_pt, ckpt_dir / "yolov8_underwater.pt")
        print(f"[yolo] Successfully updated canonical detector: {ckpt_dir / 'yolov8_underwater.pt'}")
        
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train high-performance underwater YOLO detector")
    parser.add_argument("--data_yaml", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "ruod" / "ruod_dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Base model (yolov8n.pt, yolov8s.pt, yolov8m.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default="yolo_ruod_sota")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    
    train_yolo(
        dataset_yaml=args.data_yaml,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        lr0=args.lr0,
        patience=args.patience
    )
