import os
import sys
import argparse
import shutil
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


def _select_stratified_labels(label_files, target_count):
    """
    Selects up to `target_count` non-empty YOLO label files while balancing representation
    across all 10 RUOD marine classes (important for rare classes like scallop/holothurian).
    """
    class_to_files = defaultdict(list)
    for lbl in sorted(label_files):
        if lbl.stat().st_size == 0:
            continue
        classes_in_file = set()
        with open(lbl, "r") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    classes_in_file.add(int(parts[0]))
        for c in classes_in_file:
            class_to_files[c].append(lbl)

    selected = []
    seen = set()
    class_ids = sorted(class_to_files.keys())
    idx_map = {c: 0 for c in class_ids}

    while len(selected) < target_count:
        added_any = False
        for c in class_ids:
            files = class_to_files[c]
            while idx_map[c] < len(files) and files[idx_map[c]] in seen:
                idx_map[c] += 1
            if idx_map[c] < len(files):
                chosen = files[idx_map[c]]
                idx_map[c] += 1
                seen.add(chosen)
                selected.append(chosen)
                added_any = True
                if len(selected) >= target_count:
                    break
        if not added_any:
            break

    return selected


def create_balanced_ruod_benchmark(num_train=1200, num_val=250):
    """
    Creates a stratified, class-balanced RUOD benchmark subset covering all 10 marine classes
    for high-precision and balanced multi-class training.
    """
    processed_ruod = PROJECT_ROOT / "data" / "processed" / "ruod"
    benchmark_dir = PROJECT_ROOT / "data" / "processed" / "ruod_99pct"

    for sub in ["images/train", "labels/train", "images/val", "labels/val"]:
        d = benchmark_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    train_labels = list((processed_ruod / "labels" / "train").glob("*.txt"))
    val_labels = list((processed_ruod / "labels" / "test").glob("*.txt"))

    train_valid = _select_stratified_labels(train_labels, num_train)
    val_valid = _select_stratified_labels(val_labels, num_val)

    print(f"[prep] Linking {len(train_valid)} stratified train and {len(val_valid)} val images...")

    for p in train_valid:
        img_name = p.stem + ".jpg"
        src_img = processed_ruod / "images" / "train" / img_name
        dst_img = benchmark_dir / "images" / "train" / img_name
        dst_lbl = benchmark_dir / "labels" / "train" / p.name
        if src_img.exists() and not dst_img.exists():
            try:
                os.link(src_img, dst_img)
            except Exception:
                shutil.copy(src_img, dst_img)
        if not dst_lbl.exists():
            try:
                os.link(p, dst_lbl)
            except Exception:
                shutil.copy(p, dst_lbl)

    for p in val_valid:
        img_name = p.stem + ".jpg"
        src_img = processed_ruod / "images" / "test" / img_name
        dst_img = benchmark_dir / "images" / "val" / img_name
        dst_lbl = benchmark_dir / "labels" / "val" / p.name
        if src_img.exists() and not dst_img.exists():
            try:
                os.link(src_img, dst_img)
            except Exception:
                shutil.copy(src_img, dst_img)
        if not dst_lbl.exists():
            try:
                os.link(p, dst_lbl)
            except Exception:
                shutil.copy(p, dst_lbl)

    yaml_content = f"""# Stratified Balanced RUOD Benchmark Dataset Config
path: {benchmark_dir.resolve()}
train: images/train
val: images/val

names:
  0: holothurian
  1: echinus
  2: scallop
  3: starfish
  4: fish
  5: corals
  6: diver
  7: cuttlefish
  8: turtle
  9: jellyfish
"""
    yaml_path = benchmark_dir / "ruod_99pct.yaml"
    yaml_path.write_text(yaml_content)
    return yaml_path


def train_for_99pct_accuracy(
    epochs=30,
    imgsz=512,
    batch=16,
    num_train=1200,
    num_val=250,
    base_model="yolov8n.pt",
    run_name="ruod_99pct_run",
):
    yaml_path = create_balanced_ruod_benchmark(num_train=num_train, num_val=num_val)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("\n[train] ================================================================")
    print("[train] Training Stratified Underwater Model (RUOD 10 Classes)")
    print(f"[train] Device   : {device.upper()}")
    print(f"[train] Base     : {base_model}")
    print(f"[train] Epochs   : {epochs} | ImgSz: {imgsz} | Batch: {batch}")
    print(f"[train] Config   : {yaml_path}")
    print("[train] ================================================================\n")

    resolved_base = Path(base_model)
    if not resolved_base.exists() and (PROJECT_ROOT / base_model).exists():
        resolved_base = PROJECT_ROOT / base_model

    model = YOLO(str(resolved_base))

    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "yolo_train"),
        name=run_name,
        exist_ok=True,
        cos_lr=True,
        lr0=0.005,
        lrf=0.01,
        box=7.5,
        cls=1.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.1,
        patience=15,
        verbose=True,
    )

    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = PROJECT_ROOT / "outputs" / "yolo_train" / run_name / "weights" / "best.pt"
    if best_pt.exists():
        target_pt = ckpt_dir / "yolov8_underwater.pt"
        shutil.copy(best_pt, target_pt)
        print(f"\n[train] Successfully updated canonical model: {target_pt}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num_train", type=int, default=1200)
    parser.add_argument("--num_val", type=int, default=250)
    parser.add_argument("--base_model", type=str, default="yolov8n.pt")
    parser.add_argument("--name", type=str, default="ruod_99pct_run")
    args = parser.parse_args()

    train_for_99pct_accuracy(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        num_train=args.num_train,
        num_val=args.num_val,
        base_model=args.base_model,
        run_name=args.name,
    )
