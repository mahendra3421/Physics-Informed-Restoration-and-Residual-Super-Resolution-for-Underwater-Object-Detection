import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.udcp import get_transmission_map

class UnderwaterDataset(Dataset):
    """
    PyTorch Dataset for paired underwater image restoration training.
    Yields (degraded_img, clean_img, transmission_map, 4channel_stacked_input).
    """
    def __init__(self, data_dir, patch_size=64, is_train=True):
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.is_train = is_train
        
        self.clean_dir = self.data_dir / "clean"
        self.degraded_dir = self.data_dir / "degraded"
        self.transmission_dir = self.data_dir / "transmission"
        
        if self.clean_dir.exists():
            self.clean_images = sorted(list(self.clean_dir.glob("*.jpg")) + list(self.clean_dir.glob("*.png")))
        elif (self.data_dir / "images" / "train").exists():
            self.clean_dir = self.data_dir / "images" / ("train" if is_train else "test")
            self.clean_images = sorted(list(self.clean_dir.glob("*.jpg")) + list(self.clean_dir.glob("*.png")))
        else:
            self.clean_images = sorted(list(self.data_dir.glob("*.jpg")) + list(self.data_dir.glob("*.png")))
            
        if len(self.clean_images) == 0:
            raise FileNotFoundError(f"No images found in {self.clean_dir} or {self.data_dir}")
            
    def __len__(self):
        return len(self.clean_images)
        
    def __getitem__(self, idx):
        clean_path = self.clean_images[idx]
        img_name = clean_path.name
        degraded_path = self.degraded_dir / img_name
        trans_path = self.transmission_dir / f"{clean_path.stem}_trans.png"
        
        # Load clean image
        clean_bgr = cv2.imread(str(clean_path))
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        # Load degraded image (fallback to clean if missing)
        if degraded_path.exists():
            degraded_bgr = cv2.imread(str(degraded_path))
            degraded_rgb = cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        else:
            degraded_rgb = clean_rgb.copy()
            
        # Load cached transmission map or compute on the fly
        if trans_path.exists():
            trans_map = cv2.imread(str(trans_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        else:
            trans_map = get_transmission_map(degraded_rgb)
            
        # Random crop during training
        h, w, _ = clean_rgb.shape
        if self.patch_size and self.patch_size < min(h, w):
            if self.is_train:
                top = np.random.randint(0, h - self.patch_size + 1)
                left = np.random.randint(0, w - self.patch_size + 1)
            else:
                top = (h - self.patch_size) // 2
                left = (w - self.patch_size) // 2
                
            clean_rgb = clean_rgb[top:top+self.patch_size, left:left+self.patch_size]
            degraded_rgb = degraded_rgb[top:top+self.patch_size, left:left+self.patch_size]
            trans_map = trans_map[top:top+self.patch_size, left:left+self.patch_size]
        else:
            # Resize if image is smaller than patch size
            if self.patch_size:
                clean_rgb = cv2.resize(clean_rgb, (self.patch_size, self.patch_size))
                degraded_rgb = cv2.resize(degraded_rgb, (self.patch_size, self.patch_size))
                trans_map = cv2.resize(trans_map, (self.patch_size, self.patch_size))
                
        # Convert to PyTorch tensors (C, H, W)
        clean_tensor = torch.from_numpy(clean_rgb.transpose(2, 0, 1)).float()
        degraded_tensor = torch.from_numpy(degraded_rgb.transpose(2, 0, 1)).float()
        trans_tensor = torch.from_numpy(trans_map[np.newaxis, :, :]).float()
        
        # 4-channel input: [R, G, B, T]
        stacked_input = torch.cat([degraded_tensor, trans_tensor], dim=0)
        
        return {
            "degraded": degraded_tensor,
            "clean": clean_tensor,
            "transmission": trans_tensor,
            "stacked_input": stacked_input,
            "filename": img_name
        }
