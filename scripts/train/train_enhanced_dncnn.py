import os
import sys
import argparse
from pathlib import Path

# Add project root to python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from models.denoising.enhanced_dncnn import EnhancedDnCNN
from scripts.train.losses import CombinedLoss
from scripts.data.dataset_loader import UnderwaterDataset

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
LOGS_DIR = OUTPUTS_DIR / "logs"

def train_enhanced_dncnn(data_dir, epochs=3, batch_size=4, lr=1e-3, patch_size=64, device="cpu"):
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    writer = SummaryWriter(log_dir=str(LOGS_DIR / "enhanced_dncnn"))
    
    # 1. Dataset & DataLoader
    full_dataset = UnderwaterDataset(data_dir=data_dir, patch_size=patch_size, is_train=True)
    val_size = max(int(len(full_dataset) * 0.2), 1)
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    print(f"[train] Training Enhanced DnCNN (4-Channel [RGB+T], RDB + CBAM): {train_size} train, {val_size} val samples | device={device}")
    
    # 2. Model, Loss, Optimizer
    model = EnhancedDnCNN(in_channels=4, out_channels=3, features=64, num_blocks=4).to(device)
    criterion = CombinedLoss(w_char=1.0, w_perceptual=0.1, w_color=0.1, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_psnr = 0.0
    best_ckpt_path = CHECKPOINTS_DIR / "enhanced_dncnn_best.pt"
    
    # 3. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            stacked_input = batch["stacked_input"].to(device)  # [B, 4, H, W]
            clean = batch["clean"].to(device)                 # [B, 3, H, W]
            
            optimizer.zero_grad()
            output = model(stacked_input)
            loss, loss_dict = criterion(output, clean)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * stacked_input.size(0)
            
        train_loss = train_loss / train_size
        writer.add_scalar("Loss/Train_Combined", train_loss, epoch)
        
        # Validation Loop
        model.eval()
        val_psnr = 0.0
        with torch.no_grad():
            for batch in val_loader:
                stacked_input = batch["stacked_input"].to(device)
                clean = batch["clean"].to(device)
                output = model(stacked_input)
                
                clean_np = clean.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                output_np = output.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                
                val_psnr += psnr_metric(clean_np, output_np, data_range=1.0)
                
        val_psnr = val_psnr / val_size
        writer.add_scalar("PSNR/Val_dB", val_psnr, epoch)
        
        print(f"Epoch [{epoch}/{epochs}] - Combined Loss: {train_loss:.6f} | Val PSNR: {val_psnr:.2f} dB")
        
        if val_psnr > best_psnr or epoch == 1:
            best_psnr = val_psnr
            torch.save(model.state_dict(), best_ckpt_path)
            
    print(f"[train] Finished! Best Checkpoint saved to {best_ckpt_path} (Val PSNR: {best_psnr:.2f} dB)")
    writer.close()
    return best_ckpt_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "tiny_dataset"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch_size", type=int, default=64)
    args = parser.parse_args()
    
    train_enhanced_dncnn(args.data_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patch_size=args.patch_size)
