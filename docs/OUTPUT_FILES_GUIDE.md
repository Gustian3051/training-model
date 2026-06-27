# Panduan Output File

## Training

Output training tersimpan di folder versi, misalnya:

```text
cnn_results/v2_optimized/
```

File penting:

- `cuda_diagnostics.json`: informasi apakah CUDA/GPU aktif.
- `dataset_distribution.csv`: jumlah data per split dan class.
- `label.txt`: label untuk Flutter/TFLite.
- `labels.json`: label dalam format JSON.
- `training_summary.csv`: ringkasan hasil training semua arsitektur.
- `v2_optimized_final_mobilenetv3_small.pth`: checkpoint final MobileNetV3-Small.
- `v2_optimized_final_efficientnet_b0.pth`: checkpoint final EfficientNet-B0.
- `v2_optimized_final_shufflenetv2_x1_0.pth`: checkpoint final ShuffleNetV2.
- `*_history_*.json`: riwayat loss dan F1.

## Evaluation

Output evaluasi tersimpan di:

```text
cnn_results/evaluation/
```

File penting:

- `overall_evaluation_results_3class_only.csv`: metrik utama 3 class hama untuk BAB IV.
- `overall_evaluation_results_4class_internal.csv`: metrik internal 4 class.
- `<nama_model>/classification_report_main_3class.csv`: precision, recall, F1 3 class.
- `<nama_model>/confusion_matrix_main_3class.png`: confusion matrix 3 class.
- `<nama_model>/confusion_matrix_3class_with_other_prediction.csv`: audit jika model memprediksi `tidak_ada_hama` pada citra hama.
- `<nama_model>/classification_report_full_4class.csv`: laporan internal 4 class.
- `<nama_model>/raw_predictions.csv`: prediksi mentah untuk audit.

## Benchmark Arsitektur

Output benchmark tersimpan di:

```text
cnn_results/benchmark_architectures/
```

File penting:

- `benchmark_architectures_summary.csv`: tabel perbandingan semua model.
- `best_model_by_f1.csv`: model terbaik berdasarkan F1 Macro.
- `benchmark_accuracy.png`: grafik accuracy.
- `benchmark_f1_macro.png`: grafik F1 Macro.
- `benchmark_latency_per_image_ms.png`: grafik latency per image.
- `benchmark_throughput_fps.png`: grafik throughput.
- `benchmark_model_size_mb.png`: grafik ukuran model.

## Convert

Output convert tersimpan di:

```text
cnn_results/exported_models/<nama_checkpoint>/
```

File penting:

- `*.onnx`: hasil export PyTorch ke ONNX.
- `saved_model/`: TensorFlow SavedModel.
- `*_fp32.tflite`: model TFLite FP32.
- `*_fp16.tflite`: model TFLite FP16.
- `*_dynamic_range.tflite`: quantization dynamic range.
- `*_full_int8.tflite`: full integer quantization.
- `export_summary.json`: ringkasan file export dan preprocessing.
- `label.txt`: urutan label untuk Flutter.
- `labels.json`: urutan label format JSON.
