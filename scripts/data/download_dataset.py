import os
import sys
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def download_ruod():
    """Clones/downloads the RUOD dataset into data/raw/RUOD."""
    target_dir = RAW_DATA_DIR / "RUOD"
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[download] RUOD already exists at {target_dir}")
        return
        
    print(f"[download] Cloning RUOD dataset repository into {target_dir}...")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "https://github.com/dlut-dimt/RUOD.git", str(target_dir)]
    res = subprocess.run(cmd)
    if res.returncode == 0:
        print(f"[download] Successfully downloaded RUOD to {target_dir}")
    else:
        print(f"[download] Error downloading RUOD dataset.")

def download_brackish():
    """Instructions and automated Kaggle CLI download for Brackish dataset."""
    target_dir = RAW_DATA_DIR / "Brackish"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Attempting Brackish dataset download via Kaggle CLI...")
    cmd = ["kaggle", "datasets", "download", "aalborguniversity/brackish-dataset", "-p", str(target_dir), "--unzip"]
    try:
        res = subprocess.run(cmd)
        if res.returncode == 0:
            print(f"[download] Successfully downloaded Brackish dataset to {target_dir}")
        else:
            print(f"[download] Kaggle CLI not configured or failed. Download manually from: https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset")
    except FileNotFoundError:
        print(f"[download] Kaggle CLI is not installed. To download Brackish dataset manually:\n"
              f"  1. Go to https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset\n"
              f"  2. Download & unzip into: {target_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=["ruod", "brackish", "all"], default="ruod")
    args = parser.parse_args()
    
    if args.dataset in ["ruod", "all"]:
        download_ruod()
    if args.dataset in ["brackish", "all"]:
        download_brackish()
