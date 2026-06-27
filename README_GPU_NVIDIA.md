# Panduan GPU NVIDIA GeForce GTX 1050 Ti

Project ini sudah diarahkan agar training otomatis memakai GPU jika `torch.cuda.is_available()` bernilai `True`.

## 1. Cek driver NVIDIA

Di PowerShell/CMD:

```powershell
nvidia-smi
```

Jika perintah ini gagal, install/update NVIDIA Driver terlebih dahulu.

## 2. Buat virtual environment

```powershell
cd D:\project\cnn_training
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 3. Install PyTorch CUDA

Untuk GTX 1050 Ti, gunakan wheel CUDA dari PyTorch. Contoh aman:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Setelah itu install dependency lain:

```powershell
pip install -r requirements.txt
```

## 4. Pastikan GPU terbaca

```powershell
python src/check_gpu.py
```

Output yang benar minimal memuat:

```text
cuda_available: True
gpu_name: NVIDIA GeForce GTX 1050 Ti
GPU test OK: ... cuda
```

Jika `cuda_available: False`, training tetap berjalan tetapi memakai CPU.

## 5. Jalankan training perbandingan 3 arsitektur

Script utama yang disarankan:

```powershell
python src/train_compare_architectures.py --batch-size 16 --grad-accum-steps 2
```

Model yang dilatih:

1. `mobilenetv3_small`
2. `efficientnet_b0`
3. `shufflenetv2_x1_0`

Jika muncul `CUDA out of memory`, ulangi dengan batch lebih kecil:

```powershell
python src/train_compare_architectures.py --batch-size 8 --grad-accum-steps 4
```

Jika AMP bermasalah pada GPU lama, matikan AMP:

```powershell
python src/train_compare_architectures.py --batch-size 8 --grad-accum-steps 4 --amp off
```

## 6. Evaluasi dan benchmark setelah `.pth` terbentuk

Setelah training selesai, script evaluasi otomatis mengambil `.pth` terbaik dari `training_summary.csv` kolom `best_checkpoint`:

```powershell
python src/evaluate_models.py
python src/benchmark_architectures.py
```

Atau jalankan shortcut Windows:

```powershell
.\run_after_training_evaluate_benchmark.bat
```

File penting:

```text
cnn_results\v2_optimized\training_summary.csv
cnn_results\evaluation\selected_checkpoints.csv
cnn_results\evaluation\overall_evaluation_results_best_3class_only.csv
cnn_results\benchmark_architectures\benchmark_architectures_summary.csv
cnn_results\benchmark_architectures\best_model_by_f1.csv
```

Confusion matrix disimpan per checkpoint dalam bentuk heatmap biru, misalnya:

```text
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_full_4class_count_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_full_4class_normalized_true_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_main_3class_count_blue.png
cnn_results\evaluation\<nama_checkpoint>\confusion_matrix_main_3class_normalized_true_blue.png
```

`normalized_true_blue.png` berarti nilai dinormalisasi per baris true class/kelas aktual, sehingga mudah melihat kesalahan prediksi pada masing-masing class.

## Catatan untuk skripsi

Untuk pembahasan BAB IV, bandingkan minimal:

- Accuracy
- Precision Macro
- Recall Macro
- F1 Macro
- Latency per Image
- Throughput FPS
- Model Size

MobileNetV3-Small biasanya lebih cocok untuk model yang ditanam di Flutter karena ukurannya ringan. EfficientNet-B0 dapat menjadi pembanding akurasi, sedangkan ShuffleNetV2 menjadi pembanding efisiensi model ringan.

## 7. Convert checkpoint terbaik MobileNetV3-Small ke TFLite

Install dependency khusus konversi terlebih dahulu:

```powershell
python -m pip install -r requirements-tflite.txt
python src/check_tflite_deps.py
```

Convert otomatis menggunakan `.pth` terbaik MobileNetV3-Small dari `training_summary.csv`:

```powershell
python src/convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

Atau gunakan shortcut Windows:

```powershell
.\run_convert_mobilenet_best_to_tflite.bat
```

Jika muncul error berikut:

```text
ModuleNotFoundError: No module named 'tf_keras'
```

jalankan:

```powershell
python -m pip install tf-keras
```

Nama modul Python-nya adalah `tf_keras`, tetapi nama paket pip-nya adalah `tf-keras`.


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

## Catatan khusus convert TFLite

Untuk error `ValueError: This file contains pickled (object) data` dari `onnx2tf`, gunakan versi `src/convert_to_tflite.py` terbaru. Script sudah memakai sample input lokal dari `--dataset-dir` sehingga `onnx2tf` tidak bergantung pada download sample image internal.

Command yang disarankan:

```powershell
python src/convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
```

## Evaluasi tambahan setelah training

Setelah `.pth` terbaik terbentuk, evaluasi sekarang juga membuat grafik training history, ROC curve, dan tabel AUC/ROC-AUC.

```powershell
python src\evaluate_models.py
python src\benchmark_architectures.py
```

Folder output penting:

```text
cnn_results\evaluation\training_history\
cnn_results\evaluation\<nama_checkpoint>\roc_curve_full_4class.png
cnn_results\evaluation\<nama_checkpoint>\roc_curve_main_3class.png
cnn_results\evaluation\<nama_checkpoint>\roc_auc_full_4class.csv
cnn_results\evaluation\<nama_checkpoint>\roc_auc_main_3class.csv
```
