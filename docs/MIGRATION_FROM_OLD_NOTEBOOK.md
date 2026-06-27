# Migrasi dari Notebook Lama

| Notebook Lama | Pengganti Baru |
|---|---|
| `standard/train/v1_train.ipynb` | `src/train_v1_standard.py` atau `notebooks/01_train_v1_standard.ipynb` |
| `optimized/train/v2_train.ipynb` | `src/train_v2_optimized.py` atau `notebooks/02_train_v2_optimized.ipynb` |
| `evaluation/eval.ipynb` | `src/evaluate_models.py` atau `notebooks/03_evaluate_models_3class.ipynb` |
| `convert/v1_convert.ipynb` dan `convert/v2_convert.ipynb` | `src/convert_to_tflite.py` atau `notebooks/04_convert_to_tflite.ipynb` |
| `benchmark/benchmark.ipynb` | `src/benchmark_v1_vs_v2.py` atau `notebooks/05_benchmark_v1_vs_v2.ipynb` |

Versi baru sengaja dibuat script-first supaya lebih mudah dijalankan ulang, dikontrol path-nya, dan dipakai untuk laporan.
