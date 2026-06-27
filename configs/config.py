"""
Konfigurasi utama pelatihan, evaluasi, dan konversi model CNN.

Struktur dataset yang diharapkan:
DATASET_DIR/
  train/
    penggerek_batang/
    walang_sangit/
    wereng_batang_cokelat/
    tidak_ada_hama/
  val/
    ...
  test/
    ...
"""
from pathlib import Path

# Ganti path ini sesuai lokasi dataset di laptop kamu.
DATASET_DIR = Path(r"D:\project\cnn_training\dataset")

# Output utama.
OUTPUT_ROOT = Path(r"D:\project\cnn_training\cnn_results")

IMG_SIZE = 224
SEED = 46

# GTX 1050 Ti umumnya memiliki VRAM 4 GB, jadi batch size dibuat aman.
# Jika masih muncul CUDA out of memory, turunkan ke 8.
GPU_SAFE_BATCH_SIZE = 16
GPU_SAFE_NUM_WORKERS = 0  # Windows lebih aman 0. Bisa naikkan 2 jika stabil.

# Urutan label dibuat tetap agar sama antara PyTorch, TFLite, Flutter, dan backend.
# Jangan mengandalkan urutan alfabet ImageFolder karena bisa mengubah index label.
CLASS_NAMES = [
    "penggerek_batang",
    "walang_sangit",
    "wereng_batang_cokelat",
    "tidak_ada_hama",
]

# Untuk laporan evaluasi utama, hanya 3 class hama yang dicantumkan.
REPORT_CLASS_NAMES = [
    "penggerek_batang",
    "walang_sangit",
    "wereng_batang_cokelat",
]

# Distribusi dataset berdasarkan penelitian. Nilai ini adalah JUMLAH PER CLASS,
# bukan total seluruh class. Dengan 4 class, total aktual menjadi:
# train = 4 x 1000 = 4000, val = 4 x 213 = 852, test = 4 x 213 = 852.
EXPECTED_PER_CLASS_DISTRIBUTION = {
    "train": 1000,
    "val": 213,
    "test": 213,
}
EXPECTED_TOTAL_DISTRIBUTION = {
    split: expected * len(CLASS_NAMES)
    for split, expected in EXPECTED_PER_CLASS_DISTRIBUTION.items()
}

# Backward compatibility untuk script lama. Berisi total per split.
EXPECTED_DISTRIBUTION = EXPECTED_TOTAL_DISTRIBUTION

# Arsitektur yang dibandingkan pada penelitian.
# Urutan ini akan dipakai otomatis oleh train_v1_standard.py dan train_v2_optimized.py.
ARCHITECTURES = [
    "mobilenetv3_small",
    "efficientnet_b0",
    "shufflenetv2_x1_0",
]

# ImageNet normalization. Flutter preprocessing harus mengikuti nilai ini untuk model FP32/FP16.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
