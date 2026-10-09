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
from models.denoising.enhanced_dncnn import EnhancedDnCNN
from scripts.data.dataset_loader import UnderwaterDataset
from scripts.data.synthetic_degradation import apply_underwater_degradation
from scripts.data.udcp import get_transmission_map

def evaluate_models(baseline_ckpt, enhanced_ckpt, data_dir, noise_levels=[0, 3, 5, 10, 15, 20], device="cpu"):
    baseline_path = Path(baseline_ckpt)
    enhanced_path = Path(enhanced_ckpt)
    
    # 1. Load Baseline Model
    baseline_model = DnCNN(channels=3, num_layers=17, features=64).to(device)
    if baseline_path.exists():
        baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    baseline_model.eval()
    
    # 2. Load Enhanced Model
    enhanced_model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    if enhanced_path.exists():
        enhanced_model.load_state_dict(torch.load(enhanced_path, map_location=device))
    enhanced_model.eval()
    
    dataset = UnderwaterDataset(data_dir=data_dir, patch_size=None, is_train=False)
    
    print(f"\n=========================================================================================================")
    print(f"                               PHASE 2 ENHANCED MODEL EVALUATION REPORT                                  ")
    print(f"=========================================================================================================")
    print(f" Noise (dB) |  Baseline PSNR  |  Enhanced PSNR  |  Baseline SSIM  |  Enhanced SSIM  |  PSNR Gain (dB) ↑ ")
    print(f"---------------------------------------------------------------------------------------------------------")
    
    results = {}
    
    for noise_db in noise_levels:
        b_psnr_list, e_psnr_list = [], []
        b_ssim_list, e_ssim_list = [], []
        
        with torch.no_grad():
            for i in range(len(dataset)):
                sample = dataset[i]
                clean = sample["clean"].numpy().transpose(1, 2, 0)
                
                # Apply noise level
                if noise_db > 0:
                    degraded = apply_underwater_degradation(clean, noise_level_db=noise_db)
                else:
                    degraded = clean.copy()
                    
                # Baseline 3-channel input
                deg_3ch = torch.from_numpy(degraded.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
                
                # Enhanced 4-channel input [R, G, B, T]
                t_map = get_transmission_map(degraded)
                t_tensor = torch.from_numpy(t_map[np.newaxis, :, :]).float().to(device)
                deg_4ch = torch.cat([deg_3ch, t_tensor.unsqueeze(0)], dim=1)
                
                # Forward passes
                res_b = baseline_model(deg_3ch).squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                res_e = enhanced_model(deg_4ch).squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                
                # Metrics
                p_b = psnr_metric(clean, res_b, data_range=1.0)
                p_e = psnr_metric(clean, res_e, data_range=1.0)
                s_b = ssim_metric(clean, res_b, channel_axis=2, data_range=1.0)
                s_e = ssim_metric(clean, res_e, channel_axis=2, data_range=1.0)
                
                b_psnr_list.append(p_b)
                e_psnr_list.append(p_e)
                b_ssim_list.append(s_b)
                e_ssim_list.append(s_e)
                
        avg_b_psnr = np.mean(b_psnr_list)
        avg_e_psnr = np.mean(e_psnr_list)
        avg_b_ssim = np.mean(b_ssim_list)
        avg_e_ssim = np.mean(e_ssim_list)
        gain = avg_e_psnr - avg_b_psnr
        
        results[noise_db] = {
            "baseline_psnr": avg_b_psnr, "enhanced_psnr": avg_e_psnr,
            "baseline_ssim": avg_b_ssim, "enhanced_ssim": avg_e_ssim,
            "gain": gain
        }
        
        print(f"   {noise_db:02d} dB    |    {avg_b_psnr:6.2f} dB   |    {avg_e_psnr:6.2f} dB   |     {avg_b_ssim:6.4f}    |     {avg_e_ssim:6.4f}    |   +{gain:5.2f} dB   ")
        
    print(f"=========================================================================================================\n")
    return results

if __name__ == "__main__":
    b_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "dncnn_baseline_best.pt"
    e_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "enhanced_dncnn_best.pt"
    data_folder = PROJECT_ROOT / "data" / "processed" / "tiny_dataset"
    evaluate_models(b_ckpt, e_ckpt, data_folder)
