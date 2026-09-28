import os
import sys
import torch
import numpy as np
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import mean_squared_error as mse_metric
from skimage.metrics import structural_similarity as ssim_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.denoising.dncnn_baseline import DnCNN
from scripts.data.dataset_loader import UnderwaterDataset
from scripts.data.synthetic_degradation import apply_underwater_degradation

def evaluate_baseline(ckpt_path, data_dir, noise_levels=[0, 3, 5, 10, 15, 20], device="cpu"):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        
    # Load model
    model = DnCNN(channels=3, num_layers=17, features=64).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    dataset = UnderwaterDataset(data_dir=data_dir, patch_size=None, is_train=False)
    
    print(f"\n=======================================================")
    print(f"       BASELINE DnCNN EVALUATION REPORT (Phase 1)      ")
    print(f"=======================================================")
    print(f"Noise (dB) |  PSNR (dB) ↑  |    MSE ↓     |   SSIM ↑    ")
    print(f"-------------------------------------------------------")
    
    results = {}
    
    for noise_db in noise_levels:
        psnr_list, mse_list, ssim_list = [], [], []
        
        with torch.no_grad():
            for i in range(len(dataset)):
                sample = dataset[i]
                clean = sample["clean"].numpy().transpose(1, 2, 0)
                
                # Apply specific noise level for benchmark evaluation
                if noise_db > 0:
                    degraded = apply_underwater_degradation(clean, noise_level_db=noise_db)
                else:
                    degraded = clean.copy()
                    
                degraded_tensor = torch.from_numpy(degraded.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
                
                output = model(degraded_tensor)
                restored = output.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                
                # Calculate metrics
                p = psnr_metric(clean, restored, data_range=1.0)
                m = mse_metric(clean, restored)
                s = ssim_metric(clean, restored, channel_axis=2, data_range=1.0)
                
                psnr_list.append(p)
                mse_list.append(m)
                ssim_list.append(s)
                
        avg_psnr = np.mean(psnr_list)
        avg_mse = np.mean(mse_list)
        avg_ssim = np.mean(ssim_list)
        
        results[noise_db] = {"psnr": avg_psnr, "mse": avg_mse, "ssim": avg_ssim}
        print(f"  {noise_db:02d} dB    |   {avg_psnr:6.2f}    |  {avg_mse:10.6f}  |   {avg_ssim:6.4f}  ")
        
    print(f"=======================================================\n")
    return results

if __name__ == "__main__":
    ckpt_file = PROJECT_ROOT / "outputs" / "checkpoints" / "dncnn_baseline_best.pt"
    data_folder = PROJECT_ROOT / "data" / "processed" / "tiny_dataset"
    evaluate_baseline(ckpt_file, data_folder)
