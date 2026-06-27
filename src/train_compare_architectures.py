"""
Shortcut training perbandingan arsitektur utama.

Script ini menjalankan konfigurasi V2 optimized untuk tiga model penelitian:
- MobileNetV3-Small
- EfficientNet-B0
- ShuffleNetV2 x1.0

Contoh:
python src/train_compare_architectures.py --batch-size 16
python src/train_compare_architectures.py --models mobilenetv3_small efficientnet_b0 shufflenetv2_x1_0 --batch-size 8
"""
from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_v2_optimized import main


if __name__ == "__main__":
    main()
