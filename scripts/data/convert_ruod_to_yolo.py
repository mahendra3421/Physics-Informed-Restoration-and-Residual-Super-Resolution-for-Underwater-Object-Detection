import os
import sys
import json
import shutil
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.unify_annotations import to_yolo_format

RUOD_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "RUOD"
if not RUOD_RAW_DIR.exists() and (PROJECT_ROOT / "data" / "RUOD").exists():
    RUOD_RAW_DIR = PROJECT_ROOT / "data" / "RUOD"

OUTPUT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "ruod"

def convert_coco_json(json_path, img_dir, out_img_dir, out_label_dir, class_map, max_samples=None):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    cat_id_to_name = {c['id']: c['name'] for c in data['categories']}
    img_id_to_info = {i['id']: i for i in data['images']}
    
    img_id_to_boxes = {i['id']: [] for i in data['images']}
    for ann in data['annotations']:
        img_id = ann['image_id']
        cat_name = cat_id_to_name[ann['category_id']]
        bbox = ann['bbox'] # [xmin, ymin, width, height] in COCO format
        xmin, ymin, w, h = bbox
        xmax = xmin + w
        ymax = ymin + h
        img_id_to_boxes[img_id].append((cat_name, xmin, ymin, xmax, ymax))
        
    total_imgs = len(data['images']) if max_samples is None else min(len(data['images']), max_samples)
    print(f"[ruod] Converting {total_imgs} images from {json_path.name}...")
    
    count = 0
    for img_id, info in tqdm(list(img_id_to_info.items())[:total_imgs]):
        file_name = info['file_name']
        img_w = info['width']
        img_h = info['height']
        
        src_img_path = img_dir / file_name
        if not src_img_path.exists():
            continue
            
        boxes = img_id_to_boxes.get(img_id, [])
        yolo_lines = to_yolo_format(boxes, img_w, img_h, class_map)
        
        # Link or copy image file (prefer hardlink/symlink to save disk and time)
        dst_img_path = out_img_dir / file_name
        if not dst_img_path.exists():
            try:
                os.link(src_img_path, dst_img_path)
            except Exception:
                try:
                    os.symlink(src_img_path.resolve(), dst_img_path)
                except Exception:
                    shutil.copy(src_img_path, dst_img_path)
            
        # Save YOLO annotation txt file
        txt_name = Path(file_name).stem + ".txt"
        with open(out_label_dir / txt_name, 'w') as f:
            f.write("\n".join(yolo_lines))
            
        count += 1
        
    print(f"[ruod] Successfully converted {count} images and annotations.")

def main(max_samples=None):
    ann_dir = RUOD_RAW_DIR / "RUOD_ANN"
    pic_dir = RUOD_RAW_DIR / "RUOD_pic"
    
    if not ann_dir.exists() or not pic_dir.exists():
        print(f"[error] RUOD directory missing RUOD_ANN or RUOD_pic at {RUOD_RAW_DIR}")
        return
        
    # Read classes from train JSON
    with open(ann_dir / "instances_train.json") as f:
        train_data = json.load(f)
    classes = [c['name'] for c in train_data['categories']]
    class_map = {name: idx for idx, name in enumerate(classes)}
    
    # Save dataset yaml config for YOLO training
    yaml_content = f"""# YOLOv8 RUOD Dataset Config
path: {OUTPUT_PROCESSED_DIR.resolve()}
train: images/train
val: images/test

names:
"""
    for idx, name in enumerate(classes):
        yaml_content += f"  {idx}: {name}\n"
        
    OUTPUT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PROCESSED_DIR / "ruod_dataset.yaml", "w") as f:
        f.write(yaml_content)
        
    print(f"[ruod] Class Mapping ({len(classes)} classes): {class_map}")
    
    # Convert Train Split
    convert_coco_json(
        json_path=ann_dir / "instances_train.json",
        img_dir=pic_dir / "train",
        out_img_dir=OUTPUT_PROCESSED_DIR / "images" / "train",
        out_label_dir=OUTPUT_PROCESSED_DIR / "labels" / "train",
        class_map=class_map,
        max_samples=max_samples
    )
    
    # Convert Test Split
    test_samples = int(max_samples * 0.25) if max_samples else None
    convert_coco_json(
        json_path=ann_dir / "instances_test.json",
        img_dir=pic_dir / "test",
        out_img_dir=OUTPUT_PROCESSED_DIR / "images" / "test",
        out_label_dir=OUTPUT_PROCESSED_DIR / "labels" / "test",
        class_map=class_map,
        max_samples=test_samples
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=None, help="Max images to convert")
    args = parser.parse_args()
    main(max_samples=args.max_samples)
