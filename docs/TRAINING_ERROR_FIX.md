# Perbaikan Error Training

Perbaikan ini menangani dua masalah yang muncul saat menjalankan:

```powershell
python src/train_v1_standard.py
```

## 1. Unsupported model_name: efficientnet_v2_s

Penyebab: `config.py` memakai nama `efficientnet_v2_s`, sedangkan `common.py` sebelumnya hanya mengenali `efficientnetv2_s`.

Perbaikan:
- Ditambahkan fungsi `normalize_model_name(...)` di `src/common.py`.
- Alias `efficientnet_v2_s` sekarang otomatis dibaca sebagai `efficientnetv2_s`.
- Alias lain seperti `mobilenet_v3_small` juga didukung.

## 2. Warning distribusi dataset salah

Dataset kamu berisi 1000 gambar train per class dan 213 gambar val/test per class. Dengan 4 class, totalnya menjadi:

- train = 4000
- val = 852
- test = 852

Sebelumnya script membandingkan angka 1000 dengan total train 4000, sehingga muncul warning yang membingungkan.

Perbaikan:
- `EXPECTED_PER_CLASS_DISTRIBUTION` ditambahkan di `configs/config.py`.
- Script sekarang mengecek jumlah per class, bukan membandingkan angka per class dengan total split.

## Default arsitektur

Agar training tidak terlalu lama di CPU dan sesuai deployment Flutter, default `ARCHITECTURES` sekarang hanya:

```python
ARCHITECTURES = ["mobilenetv3_small"]
```

Jika ingin benchmark arsitektur tambahan, ubah manual menjadi:

```python
ARCHITECTURES = ["mobilenetv3_small", "efficientnetv2_s", "shufflenetv2_x1_0"]
```
