from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.common import print_cuda_diagnostics


def main():
    print_cuda_diagnostics()
    if torch.cuda.is_available():
        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        print("GPU test OK:", y.shape, y.device)
    else:
        print("GPU test dilewati karena torch.cuda.is_available() = False")


if __name__ == "__main__":
    main()
