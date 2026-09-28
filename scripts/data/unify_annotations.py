import os
import argparse
from pathlib import Path

def to_yolo_format(boxes, image_w, image_h, class_map):
    """
    boxes: list of (class_name, xmin, ymin, xmax, ymax) in pixel coords
    image_w: image width in pixels
    image_h: image height in pixels
    class_map: dict mapping class_name (str) -> class_id (int)
    Returns: list of strings "class_id x_center y_center w h" (normalized)
    """
    lines = []
    for class_name, xmin, ymin, xmax, ymax in boxes:
        if class_name not in class_map:
            continue
        class_id = class_map[class_name]
        
        # Clamp coordinates to image boundaries
        xmin = max(0.0, float(xmin))
        ymin = max(0.0, float(ymin))
        xmax = min(float(image_w), float(xmax))
        ymax = min(float(image_h), float(ymax))
        
        box_w = xmax - xmin
        box_h = ymax - ymin
        
        if box_w <= 0 or box_h <= 0:
            continue
            
        x_center = ((xmin + xmax) / 2.0) / image_w
        y_center = ((ymin + ymax) / 2.0) / image_h
        w = box_w / image_w
        h = box_h / image_h
        
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
    return lines
