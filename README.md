# CNN Training, Evaluation, Convert, dan Benchmark Arsitektur - Agri Padi

Paket ini sudah di-update untuk membandingkan 3 arsitektur CNN:

1. **MobileNetV3-Small** (`mobilenetv3_small`)
2. **EfficientNet-B0** (`efficientnet_b0`)
3. **ShuffleNetV2 x1.0** (`shufflenetv2_x1_0`)

Project juga sudah disiapkan agar bisa memakai **GPU NVIDIA GeForce GTX 1050 Ti** melalui CUDA PyTorch.

## Dataset

Model dilatih dengan 4 kelas:

1. `penggerek_batang`
2. `walang_sangit`
3. `wereng_batang_cokelat`
4. `tidak_ada_hama`

Distribusi dataset yang digunakan sebagai acuan penelitian:

| Split | Jumlah per Class | Total 4 Class |
|---|---:|---:|
| Train | 1000 | 4000 |
| Validation | 213 | 852 |
| Test | 213 | 852 |

Model tetap dilatih dengan **4 kelas**, tetapi laporan evaluasi utama dibuat hanya untuk **3 kelas hama**:

- `penggerek_batang`
- `walang_sangit`
- `wereng_batang_cokelat`

Kelas `tidak_ada_hama` tetap dipakai sebagai kelas kontrol pada training dan full internal evaluation.

## Struktur

```text
cnn_training/
├─ configs/
│  └─ config.py
├─ src/
│  ├─ common.py
│  ├─ check_gpu.py
│  ├─ train_compare_architectures.py
│  ├─ train_v1_standard.py
│  ├─ train_v2_optimized.py
│  ├─ evaluate_models.py
│  ├─ convert_to_tflite.py
│  ├─ benchmark_architectures.py
│  └─ benchmark_v1_vs_v2.py
├─ notebooks/
├─ docs/
├─ README_GPU_NVIDIA.md
├─ requirements.txt
├─ requirements-cuda-cu118.txt
└─ run_train_compare_gpu.bat
```

## Konfigurasi path

Edit path di:

```text
configs/config.py
```

Terutama:

```python
DATASET_DIR = Path(r"D:\project\cnn_training\dataset")
OUTPUT_ROOT = Path(r"D:\project\cnn_training\cnn_results")
```

Default arsitektur yang dibandingkan:

```python
ARCHITECTURES = [
    "mobilenetv3_small",
    "efficientnet_b0",
    "shufflenetv2_x1_0",
]
```

## Install dependency GPU NVIDIA

Panduan lengkap ada di:

```text
README_GPU_NVIDIA.md
```

Ringkasnya:

```powershell
cd D:\project\cnn_training
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Cek GPU:

```powershell
python src/check_gpu.py
```

Output yang diharapkan:

```text
cuda_available: True
gpu_name: NVIDIA GeForce GTX 1050 Ti
GPU test OK: ... cuda
```

## Training utama: perbandingan 3 arsitektur

Script yang disarankan:

```powershell
python src/train_compare_architectures.py --batch-size 16 --grad-accum-steps 2
```

Script ini menjalankan konfigurasi **V2 optimized** untuk:

- MobileNetV3-Small
- EfficientNet-B0
- ShuffleNetV2 x1.0

Jika VRAM GTX 1050 Ti tidak cukup:

```powershell
python src/train_compare_architectures.py --batch-size 8 --grad-accum-steps 4
```

Jika AMP bermasalah pada GPU lama:

```powershell
python src/train_compare_architectures.py --batch-size 8 --grad-accum-steps 4 --amp off
```

## Training V1 dan V2 manual

V1 baseline:

```powershell
python src/train_v1_standard.py --batch-size 16
```

V2 optimized:

```powershell
python src/train_v2_optimized.py --batch-size 16 --grad-accum-steps 2
```

Melatih model tertentu saja:

```powershell
python src/train_v2_optimized.py --models mobilenetv3_small --batch-size 16
python src/train_v2_optimized.py --models efficientnet_b0 shufflenetv2_x1_0 --batch-size 8
```

## Evaluasi model setelah training selesai

Default evaluasi sekarang otomatis mengambil `.pth` terbaik dari `cnn_results\v2_optimized\training_summary.csv`, yaitu kolom `best_checkpoint`. Jadi setelah training selesai, jalankan:

```powershell
python src/evaluate_models.py
```

Evaluasi checkpoint tertentu tetap bisa dilakukan manual:

```powershell
python src/evaluate_models.py --checkpoint "D:\project\cnn_training\cnn_results\v2_optimized\v2_optimized_best_mobilenetv3_small_fine.pth"
```

Jika ingin mengevaluasi semua checkpoint yang ditemukan:

```powershell
python src/evaluate_models.py --selection all
```

Output evaluasi utama:

```text
cnn_results\evaluation\selected_checkpoints.csv
cnn_results\evaluation\overall_evaluation_results_best.csv
cnn_results\evaluation\overall_evaluation_results_best_3class_only.csv
cnn_results\evaluation\overall_evaluation_results_best_4class_internal.csv
```

Setiap model juga menghasilkan confusion matrix gaya umum berwarna biru:

```text
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_full_4class_count_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_full_4class_normalized_true_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_main_3class_count_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_main_3class_normalized_true_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_3class_with_other_prediction_count_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_3class_with_other_prediction_normalized_true_blue.png
```

Keterangan: sumbu Y adalah `True Class / Kelas Aktual`, sumbu X adalah `Predicted Class / Kelas Prediksi`. File `normalized_true_blue.png` menampilkan persentase per baris true class.

Catatan hasil CSV/console: setiap model sengaja memiliki dua baris evaluasi. Kolom `Report Scope` membedakan:

- `full_4class_internal`: evaluasi lengkap 4 class, termasuk `tidak_ada_hama`, untuk audit internal.
- `main_3_pest_classes`: evaluasi utama untuk laporan 3 class hama. Jika gambar hama diprediksi sebagai `tidak_ada_hama`, kesalahan tetap dihitung melalui kolom `Predicted Outside 3-Class Count` dan matrix `3class_with_other_prediction`.

Warning sklearn `y_pred contains classes not in y_true` sudah dihindari dengan perhitungan balanced accuracy manual untuk evaluasi 3 class.

## Benchmark arsitektur

```powershell
python src/benchmark_architectures.py
```

Output penting:

```text
cnn_results\benchmark_architectures\benchmark_architectures_summary.csv
cnn_results\benchmark_architectures\best_model_by_f1.csv
cnn_results\benchmark_architectures\benchmark_f1_macro.png
cnn_results\benchmark_architectures\benchmark_latency_per_image_ms.png
cnn_results\benchmark_architectures\benchmark_model_size_mb.png
```

Untuk BAB IV, bandingkan:

- Accuracy
- Precision Macro
- Recall Macro
- F1 Macro
- Latency per Image
- Throughput FPS
- Model Size

## Convert ke TFLite

Untuk model yang akan ditanam di Flutter, MobileNetV3-Small tetap paling disarankan karena ringan.

```powershell
python src/convert_to_tflite.py --checkpoint "D:\project\cnn_training\cnn_results\v2_optimized\v2_optimized_final_mobilenetv3_small.pth" --dataset-dir "D:\project\cnn_training\dataset\train"
```

Output convert:

```text
*_fp32.tflite
*_fp16.tflite
*_dynamic_range.tflite
*_full_int8.tflite
export_summary.json
label.txt
labels.json
```

## Catatan penting label

Urutan label dibuat tetap:

```text
penggerek_batang
walang_sangit
wereng_batang_cokelat
tidak_ada_hama
```

Ini penting agar output PyTorch, TFLite, Flutter, dan backend tidak salah mapping label.

## Catatan jika muncul error umum

### CUDA tidak aktif

Jalankan:

```powershell
python src/check_gpu.py
```

Jika `cuda_available: False`, install ulang PyTorch CUDA sesuai `README_GPU_NVIDIA.md`.

### CUDA out of memory

Turunkan batch size:

```powershell
python src/train_compare_architectures.py --batch-size 8 --grad-accum-steps 4
```

### `No module named configs`

Pastikan terminal berada di root folder `cnn_training`, yaitu folder yang berisi `src/`, `configs/`, dan `requirements.txt`.

Alternatif:

```powershell
python -m src.train_compare_architectures
```


## 8. Convert ke TFLite

Install dependency khusus konversi TFLite terlebih dahulu:

```powershell
python -m pip install -r requirements-tflite.txt
python src/check_tflite_deps.py
```

Convert checkpoint terbaik MobileNetV3-Small secara otomatis dari `training_summary.csv`:

```powershell
python src/convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

Atau gunakan file `.pth` tertentu secara manual:

```powershell
python src/convert_to_tflite.py --checkpoint "D:\project\cnn_training\cnn_results\v2_optimized\v2_optimized_best_mobilenetv3_small_fine.pth" --dataset-dir "D:\project\cnn_training\dataset\train"
```

Jika muncul error `No module named 'tf_keras'`, jalankan:

```powershell
python -m pip install tf-keras
```

Output:

```text
*_fp32.tflite
*_fp16.tflite
*_dynamic_range.tflite
*_full_int8.tflite
label.txt
labels.json
export_summary.json
```


## Fix Dependency Konversi TFLite: onnx_graphsurgeon

Jika saat menjalankan `convert_to_tflite.py` muncul error:

```text
onnx2tf gagal di-import karena dependency 'onnx_graphsurgeon' belum ada
```

jalankan salah satu cara berikut dari virtual environment project:

```powershell
python -m pip install -r requirements-tflite.txt
```

atau install cepat khusus dependency tersebut:

```powershell
python -m pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
```

Setelah itu cek ulang:

```powershell
python src/check_tflite_deps.py
python src/convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

Untuk Windows, bisa langsung menjalankan:

```powershell
.\install_tflite_deps.bat
.\run_convert_mobilenet_best_to_tflite.bat
```

## Fix Convert: error `allow_pickle` / `pickled (object) data` dari onnx2tf

Jika muncul error seperti berikut saat proses `onnx2tf.convert()`:

```text
ValueError: This file contains pickled (object) data
```

penyebabnya biasanya bukan file `.pth`, melainkan `onnx2tf` gagal membaca sample image internal yang dicoba di-download untuk validasi input 4D RGB. Pada versi ini, `src/convert_to_tflite.py` sudah dipatch agar memakai sample lokal dari `--dataset-dir`, sehingga tidak bergantung pada download sample internal `onnx2tf`.

Jalankan ulang convert dengan command biasa:

```powershell
python src/convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

Jangan gunakan argumen berikut kecuali untuk debugging:

```powershell
--disable-onnx2tf-local-test-data
```

Jika ingin memastikan dependency masih aman:

```powershell
python -m pip install -r requirements-tflite.txt
python src/check_tflite_deps.py
```

## Fix convert TFLite: SavedModel tidak terbentuk

Jika muncul error seperti:

```text
SavedModel file does not exist at: ...\saved_model\{saved_model.pbtxt|saved_model.pb}
```

versi ini sudah memperbaiki `src/convert_to_tflite.py` agar:

1. Meminta `onnx2tf` membuat SavedModel dengan `output_signaturedefs=True`.
2. Mencari `saved_model.pb` secara rekursif jika lokasinya berbeda.
3. Jika SavedModel tetap tidak terbentuk, otomatis fallback ke `TFLiteConverter.from_keras_model()` dari model TensorFlow/Keras yang dikembalikan `onnx2tf`.

Jalankan:

```powershell
python src\convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

Jika masih gagal pada INT8, coba export FP32/FP16 dulu:

```powershell
python src\convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train" --skip-int8
```

## Update evaluasi: Training history, ROC-AUC, dan AUC

Bagian evaluasi sudah ditambah output untuk kebutuhan BAB IV skripsi:

1. Grafik training history dari file `v2_optimized_history_*.json`.
2. ROC curve per model.
3. Tabel AUC/ROC-AUC per class.
4. Kolom ringkasan `ROC-AUC Macro`, `ROC-AUC Micro`, `ROC-AUC Weighted`, `AUC Macro`, `AUC Micro`, dan `AUC Weighted` pada CSV evaluasi.

Jalankan setelah training selesai:

```powershell
python src\evaluate_models.py
python src\benchmark_architectures.py
```

Output tambahan berada di:

```text
cnn_results\evaluation\training_history\
cnn_results\evaluation\<nama_checkpoint>\roc_curve_full_4class.png
cnn_results\evaluation\<nama_checkpoint>\roc_curve_main_3class.png
cnn_results\evaluation\<nama_checkpoint>\roc_auc_full_4class.csv
cnn_results\evaluation\<nama_checkpoint>\roc_auc_main_3class.csv
```

Catatan: AUC dan ROC-AUC pada output ini mengacu pada metrik yang sama, yaitu area di bawah kurva ROC. Kolom `AUC` tetap dibuat karena beberapa format laporan skripsi menggunakan istilah AUC, sedangkan library machine learning sering menuliskannya sebagai ROC-AUC.
