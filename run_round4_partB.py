#!/usr/bin/env python3
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.utils import ResultsIO, load_config
from experiments.round4 import run_part_b


def main():
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    output_root = Path(os.environ.get("ECG_OUTPUT_ROOT", str(Path(__file__).resolve().parent / "outputs")))
    io = ResultsIO(output_root)
    data_root = Path(os.environ.get("ECG_DATA_ROOT", str(Path(__file__).resolve().parent / "data")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    res = run_part_b(cfg, io, data_root, PROJECT_ROOT, device)
    print("\nPART B COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

