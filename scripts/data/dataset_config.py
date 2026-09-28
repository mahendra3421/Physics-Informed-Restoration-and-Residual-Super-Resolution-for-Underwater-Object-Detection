import os
from pathlib import Path

# Base directory for data
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

DATASET_PRIORITY = ["uwoli", "ruod", "brackish", "urpc2020"]

DATASET_PATHS = {
    "uwoli":     DATA_ROOT / "UW-OLI",
    "ruod":      DATA_ROOT / "RUOD",
    "brackish":  DATA_ROOT / "Brackish",
    "urpc2020":  DATA_ROOT / "URPC2020",
}

def get_available_dataset():
    """Returns the first available dataset folder, in priority order."""
    for name in DATASET_PRIORITY:
        path = DATASET_PATHS[name]
        if path.exists() and any(path.iterdir()):
            print(f"[dataset] Found dataset '{name}' at {path}")
            return name, path
    print("[dataset] No raw dataset found in priority folders.")
    return None, None
