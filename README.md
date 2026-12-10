# Klasifikasi Hama Padi (4 Kelas) — Training, Ekspor Mobile, dan Dashboard

Repositori ini melatih model klasifikasi gambar hama padi (**MobileNetV3-Small**) dengan **PyTorch**, mengekspornya ke **ONNX** dan **TFLite** untuk Android/Flutter, membuat varian presisi (**fp32, fp16, fp8, int8, int16, int32**) untuk penelitian di perangkat mobile, lalu merangkum semuanya dalam satu **dashboard HTML**.

| | |
|---|---|
| **Kelas** | `penggerek_batang`, `wereng_batang_cokelat`, `walang_sangit`, `bukan_hama` |
| **Arsitektur** | MobileNetV3-Small (bobot pretrained ImageNet, input 224×224 RGB) |
| **Keluaran** | `.pth` (PyTorch), `.onnx`, `.tflite` FP32, varian ONNX fp16/fp8/int8/int16/int32, laporan evaluasi, `dashboard.html` |
| **Perangkat** | Laptop CPU saja, atau laptop dengan GPU NVIDIA (CUDA) |

> **Penting:** repositori ini **tidak menyertakan foto dataset**. Model `.pth`/`.onnx`/`.tflite` hanya ada setelah pipeline dijalankan dengan data nyata di `data/raw/`. Jangan memakai model berbobot acak (`--no-pretrained` dengan training singkat) sebagai hasil penelitian.

## Daftar isi

1. [Mulai cepat](#1-mulai-cepat)
2. [Cara kerja dan peta source code](#2-cara-kerja-dan-peta-source-code)
3. [Instalasi (CPU atau GPU NVIDIA)](#3-instalasi-cpu-atau-gpu-nvidia)
4. [Menyiapkan dataset](#4-menyiapkan-dataset)
5. [Menjalankan pipeline](#5-menjalankan-pipeline)
6. [Training, kalibrasi, dan evaluasi](#6-training-kalibrasi-dan-evaluasi)
7. [Varian presisi ONNX](#7-varian-presisi-onnx-fp32--fp16--fp8--int8--int16--int32)
8. [Dashboard](#8-dashboard)
9. [Hasil eksperimen](#9-hasil-eksperimen)
10. [Integrasi Android / Flutter](#10-integrasi-android--flutter)
11. [Troubleshooting](#11-troubleshooting)
12. [Pengujian dan batasan](#12-pengujian-dan-batasan)

---

## 1. Mulai cepat

Dari folder proyek (yang berisi `run_all.py`), di Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# taruh foto di data/raw/01 .. 04 (lihat bagian 4), lalu:
python run_all.py --open
```

`run_all.py` menjalankan **seluruh alur dengan satu perintah**: cek spesifikasi mesin → siapkan dataset → training → kalibrasi → ekspor ONNX → konversi TFLite → evaluasi → varian presisi (fp16/fp8/int8/int16/int32, QAT bila perlu) → dashboard. Hasil akhirnya `train/reports/dashboard.html`.

Perintah yang paling sering dipakai:

```powershell
python run_all.py --dry-run                 # lihat rencana langkah tanpa menjalankan apa pun
python run_all.py --provider cuda           # evaluasi ONNX di GPU NVIDIA (lihat bagian 3)
python run_all.py --retrain --prepare       # latih ulang dan buat ulang dataset dari data/raw
python run_all.py --qat never               # lewati QAT (lebih cepat)
python train/build_dashboard.py             # hanya bangun ulang dashboard dari laporan yang ada
```

## 2. Cara kerja dan peta source code

### Alur data dan artefak

```text
data/raw/01..04  ──prepare_dataset.py──►  data/dataset/{train,val,test}
                                                   │
                         train_model.py ◄──────────┘
                              │  .pth
                              ▼
                         calibrate.py  (temperature + ambang confidence, hanya data val)
                              ▼
                         export_onnx.py ──► .onnx ──convert_tflite.py──► .tflite (FP32)
                              ▼
                         evaluate_model.py  (test set; pth, onnx, tflite)
                              ▼
        export_onnx_precisions.py ──► fp16 / fp8 / int8 (PTQ) / int16 / int32 ──► (qat_train.py bila PTQ gagal)
                              ▼
                         finalize_int8.py  (pilih int8 final dari akurasi VAL)
                              ▼
                         build_dashboard.py ──► train/reports/dashboard.html
```

Prinsip yang dijaga di seluruh kode:

- **Test set tidak pernah dipakai untuk memilih apa pun** (checkpoint, ambang confidence, kalibrasi, pemilihan int8). Semua pilihan memakai data `val`; test hanya untuk laporan akhir.
- **Satu grup near-duplicate tidak pernah terpecah** ke train/val/test, agar tidak ada kebocoran data.
- **Normalisasi dan softmax ada di dalam model** (`RawPixelModel`), sehingga aplikasi mobile cukup mengirim piksel RGB 0–255 dan menerima 4 probabilitas.
- **Gerbang parity**: konversi atau evaluasi **gagal** bila prediksi antar format menyimpang melebihi batas.

### Peta file

| File | Tugas | Masukan → keluaran |
|---|---|---|
| `run_all.py` | Orkestrator satu perintah, mencatat waktu tiap langkah | argumen → semua langkah di bawah; `train/reports/run_all_summary.json` |
| `check_environment.py` | Cetak spesifikasi mesin: OS, Python, PyTorch, GPU/CUDA, ONNX Runtime dan provider-nya | — → layar |
| `config.py` | Semua parameter terpusat: kelas, arsitektur, epoch, learning rate, augmentasi, path (`set_arch`) | — |
| `recipe.py` | Komponen recipe training: EMA, MixUp/CutMix, loss CE/focal, warmup+cosine | — |
| `common.py` | Model (`build_model`, `RawPixelModel`), loader data, metrik (`calculate_metrics`), sesi ONNX Runtime (`make_ort_session`), catatan spesifikasi mesin (`machine_info`) | dipakai semua skrip |
| `reliability.py` | Interval kepercayaan bootstrap, ECE/NLL, temperature scaling, ambang confidence | prediksi → metrik |
| `imghash.py` | dHash untuk deteksi near-duplicate | gambar → hash |
| `dataset/prepare_dataset.py` | Menjalankan `clean_raw_dataset.py` → `split_dataset.py` → (opsional `augment_negative_train.py`) → `audit_dataset.py` | `data/raw` → `data/dataset` |
| `train/train_model.py` | Training dua tahap, memilih checkpoint dari val macro-F1 | dataset → `train/outputs/<arch>/<arch>.pth`, `training_history.csv`, `training_summary.json` |
| `train/calibrate.py` | Temperature scaling dan ambang confidence dari val | `.pth` → `calibration.json`, `labels.json` |
| `train/export_onnx.py` | `.pth` → `.onnx`, cek ONNX Runtime | → `<arch>.onnx`, `onnx_export.json` |
| `train/convert_tflite.py` | `.onnx` → `.tflite` FP32, uji parity di gambar val nyata | → `<arch>.tflite`, `tflite_export.json` |
| `train/evaluate_model.py` | Evaluasi test untuk `pth`/`onnx`/`tflite` + kesepakatan argmax | → `evaluation_<format>/`, `prediction_parity.json` |
| `train/compare_results.py` | Tabel ringkas antar format (`.pth`/`.onnx`/`.tflite`) | → `model_comparison.csv` |
| `train/export_onnx_precisions.py` | Membuat dan mengevaluasi fp32/fp16/fp8/int8/int16/int32 | `.onnx` → `onnx_precisions/<arch>_<presisi>.onnx`, `onnx_precision_comparison.{csv,json}` |
| `train/qat_train.py` | Quantization-aware training int8 dan ekspor ONNX | `.pth` → `<arch>_int8_qat.onnx`, `qat_history.csv`, `qat_summary.json` |
| `train/finalize_int8.py` | Menetapkan **satu** int8 final per model dari akurasi val | → `<arch>_int8.onnx`; sisanya ke `alt/` |
| `train/build_dashboard.py` + `dashboard_template.html` | Membangun dashboard dari isi laporan | `train/reports/` → `dashboard.html` |
| `train/run_pipeline.py` | Pipeline lama (training sampai evaluasi saja, tanpa presisi/dashboard); `run_all.py` mencakupnya | — |
| `tests/` | 27 pengujian: kontrak model, arsitektur, kebocoran data, kalibrasi | — |

### Struktur folder

```text
.
├── run_all.py                  # satu perintah untuk semuanya
├── check_environment.py
├── config.py  common.py  reliability.py  imghash.py
├── requirements.txt
├── data/
│   ├── raw/01..04/             # FOTO ASLI (isi manual; tidak pernah dimodifikasi)
│   ├── raw_clean/  raw_rejected/   # dibuat otomatis (hasil validasi/deduplikasi)
│   └── dataset/{train,val,test}/01..04/   # dibuat otomatis
├── dataset/                    # skrip persiapan dataset
├── train/
│   ├── *.py                    # skrip training, ekspor, evaluasi (tabel di atas)
│   ├── dashboard_template.html
│   ├── outputs/<arch>/         # <arch>.pth/.onnx/.tflite, labels.json, onnx_precisions/, qat/
│   └── reports/
│       ├── <arch>/             # history, metrik, confusion matrix, parity, evaluation_*/
│       ├── onnx_precision_comparison.{csv,json}
│       ├── run_all_summary.json
│       └── dashboard.html
└── tests/
```

## 3. Instalasi (CPU atau GPU NVIDIA)

Gunakan **Python 3.12 64-bit** (dibutuhkan `onnx2tf 2.6.9`) dan virtual environment baru.

> **Windows: prasyarat sebelum `pip install`.** Pasang *Microsoft Visual C++ Redistributable x64* terbaru (14.40 ke atas), kalau tidak konversi TFLite gagal dengan `DLL load failed while importing _pywrap_litert_interpreter_wrapper`:
> `winget install --id Microsoft.VCRedist.2015+.x64 -e`
> `python check_environment.py` (dan langkah pertama `run_all.py`) akan mendeteksi masalah ini dan berhenti di awal, sebelum training dimulai.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_environment.py
python -m pytest -q
```

`requirements.txt` memuat dependensi training sekaligus ekspor ONNX/TFLite, dengan versi terkunci (PyTorch 2.15.0, torchvision 0.29.2, dst.; sudah diuji lengkap pada Python 3.12/Windows). `numpy`, `psutil`, `pytest`, `onnx`, `onnxruntime`, `onnxscript`, dan `ai-edge-litert` dikunci pada versi yang dipersyaratkan `onnx2tf 2.6.9`; jangan mengubahnya, instalasi akan bentrok. `torch.ao.quantization` (dipakai QAT) ditandai deprecated dan akan dihapus di PyTorch mendatang, jadi jangan menaikkan `torch` tanpa menguji ulang `train/qat_train.py`. Bobot pretrained ImageNet diunduh saat training pertama, jadi perlu internet pada run pertama. Untuk Linux/macOS, aktifkan `.venv/bin/activate`.

### Laptop tanpa GPU atau dengan GPU NVIDIA

Semua langkah berjalan di CPU tanpa konfigurasi tambahan. GPU yang didukung hanya **NVIDIA (CUDA)**; AMD, Intel, dan Apple tidak didukung.

| Tahap | CPU | GPU NVIDIA |
|---|---|---|
| Training (`train_model.py`) | ya | ya, otomatis (`--device auto`; paksa dengan `--device cpu` / `cuda`) |
| Evaluasi dan latensi ONNX (`evaluate_model.py`, `export_onnx_precisions.py`) | ya (default `--provider cpu`) | `--provider cuda` (atau `auto`) |
| QAT, pembuatan/kalibrasi int8/int16, fp8/int32, ekspor ONNX/TFLite | ya | hanya CPU |

Pemasangan untuk GPU NVIDIA (perlu driver terbaru):

```powershell
# PyTorch build CUDA (versi sama dengan requirements.txt; pilih index CUDA yang tersedia untuk versi itu di https://pytorch.org/get-started/locally/)
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/<cuXXX>   # ganti <cuXXX> sesuai tabel di pytorch.org
# ONNX Runtime GPU menggantikan onnxruntime (jangan pasang keduanya)
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
python check_environment.py     # harus menampilkan nama GPU dan CUDAExecutionProvider
python run_all.py --provider cuda
```

> **Status pengujian:** jalur GPU **belum diuji** karena laptop pengembangan tidak memiliki GPU NVIDIA. Seluruh hasil di README ini berasal dari **CPU**. Versi `onnxruntime-gpu` harus cocok dengan versi CUDA/cuDNN di mesin (lihat tabel kompatibilitas resmi ONNX Runtime).

Hal yang perlu diketahui saat memakai GPU:

- Bila `--provider cuda` gagal memuat pustaka CUDA, skrip **berhenti dengan pesan error**, tidak diam-diam memakai CPU. Perangkat yang benar-benar dipakai dicatat di `latency_device` pada setiap `*_metrics.json` dan tampil di dashboard.
- Latensi GPU laptop tidak sebanding dengan CPU maupun dengan HP; jangan dibandingkan langsung.
- Evaluasi dengan `--provider cuda` **menimpa** laporan di folder yang sama. Salin laporan CPU dulu bila ingin dipertahankan (atau pakai `--reports-dir`/`--output` pada dashboard untuk membandingkan dua mesin).
- Akurasi di GPU bisa sedikit berbeda dari CPU (urutan operasi float; operator kuantisasi int8/int16 tidak seluruhnya didukung CUDA sehingga sebagian simpul jatuh ke CPU). Periksa kesepakatan argmax dengan hasil CPU sebelum menganggapnya setara. Hasil training di GPU tidak identik bit-per-bit dengan CPU walau seed sama.

## 4. Menyiapkan dataset

Simpan foto asli (tidak akan dimodifikasi) seperti ini:

```text
data/raw/
├── 01/       # penggerek batang
├── 02/       # wereng batang cokelat
├── 03/       # walang sangit
└── 04/       # bukan hama
```

Tiap kelas butuh foto valid dalam jumlah cukup untuk pembagian **70% train / 15% val / 15% test**. Jangan mencampur foto dengan label salah. Dataset pada hasil eksperimen yang tercatat di bagian 7 dan 9 (run 2026-12-10): train 3040, val 652, test 652 gambar (test: 163 per kelas).

```powershell
python dataset/prepare_dataset.py     # atau dilakukan otomatis oleh run_all.py bila data/dataset belum ada
```

Tahapannya: membersihkan file rusak dan duplikat persis → split berbasis grup near-duplicate → audit.

**Pencegahan kebocoran data:**

- `split_dataset.py` menghitung dHash 16×16 (termasuk versi cermin). Foto dengan jarak Hamming ≤ `NEAR_DUP_MAX_DISTANCE` (default 20 dari 256 bit) dikelompokkan, dan **satu grup tidak pernah terpecah** ke train/val/test. Proporsi bisa sedikit menyimpang bila ada grup besar (ada peringatan).
- Near-duplicate **lintas kelas** dianggap konflik label dan menghentikan split (override: `--allow-cross-class-near-dup`).
- `audit_dataset.py` mengulang pemeriksaan pada hasil split dan **gagal** bila ada duplikat lintas split/label.
- Keluaran peninjauan: `split_manifest.csv` dan `near_duplicate_pairs.csv`. Tinjau keduanya setiap dataset berubah.
- Batas: dHash menangkap foto yang sama atau dipotong ringan, **bukan** foto berbeda dari lokasi/sesi yang sama. Bila ada metadata sesi/lokasi, pakai itu sebagai sumber grup.

**Ketimpangan kelas:** augmentasi offline kelas `04` **mati secara default** (`prepare_dataset.py --augment-negative` untuk menyalakannya). Training memakai class weight pada loss (`--imbalance weights|sampler|none`). Kelas `04` tetap perlu data yang **beragam** (daun, tanah, tangan, serangga lain); tidak ada kode yang menggantikannya.

**Kontrak label (jangan diubah urutannya):**

| Indeks softmax | Folder | Nama internal | Nama tampilan |
|---|---|---|---|
| 0 | `01` | `penggerek_batang` | Penggerek Batang |
| 1 | `02` | `wereng_batang_cokelat` | Wereng Batang Cokelat |
| 2 | `03` | `walang_sangit` | Walang Sangit |
| 3 | `04` | `bukan_hama` | Bukan Hama |

Kelas `04` adalah *negative class*, bukan pengganti evaluasi pada gambar dunia nyata yang beragam.

## 5. Menjalankan pipeline

### Satu perintah: `run_all.py`

```powershell
python run_all.py [opsi]
```

| Opsi | Fungsi |
|---|---|
| `--arch A` | Arsitektur (hanya `mobilenet_v3_small`, default) |
| `--device auto\|cpu\|cuda` | Perangkat training (default `auto`) |
| `--provider cpu\|cuda\|auto` | Perangkat evaluasi ONNX (default `cpu`) |
| `--prepare` | Buat ulang `data/dataset` dari `data/raw` |
| `--retrain` | Latih ulang walau checkpoint sudah ada |
| `--stage1-epochs N`, `--stage2-epochs N`, `--batch-size N` | Ubah parameter training |
| `--qat never\|auto\|all` | `auto` (default): QAT hanya bila int8 PTQ-nya turun > 2 poin pada **val** |
| `--no-precisions`, `--no-dashboard` | Lewati varian presisi / dashboard |
| `--output FILE`, `--open` | Lokasi HTML dashboard / buka di browser setelah selesai |
| `--dry-run` | Tampilkan rencana tanpa menjalankan |

Perilaku bawaan yang aman:

- **Training dilewati** bila `train/outputs/<arch>/<arch>.pth` sudah ada (hindari kehilangan hasil berjam-jam); pakai `--retrain` untuk melatih ulang.
- **Dataset dilewati** bila sudah di-split (`data/dataset/split_manifest.csv` ada dan `train/`, `val/`, `test/` berisi gambar); pakai `--prepare` untuk membuat ulang. Perhatian: `prepare_dataset.py` memang menghapus dan membuat ulang `data/raw_clean` dan `data/dataset`.
- Langkah yang **gagal menghentikan** proses; ringkasan di akhir menampilkan langkah mana yang gagal dan waktu tiap langkah (`train/reports/run_all_summary.json`).
- Bila state QAT sudah tersimpan (`train/outputs/<arch>/qat/`), QAT hanya diekspor ulang (cepat), tidak dilatih ulang.

Waktu referensi (CPU AMD Ryzen AI 7 350, tanpa GPU): training sekitar 1,5 menit per epoch dengan augmentasi penuh (run terakhir: 44 epoch, sekitar 66 menit; seluruh pipeline sekitar 75 menit); maksimal 15 + 40 epoch, biasanya berhenti lebih awal oleh early stopping. Lamanya bergantung pada CPU/GPU.

### Mengulang dari awal (membersihkan hasil)

Semua hasil turunan dapat dihapus dan dibuat ulang; **foto asli di `data/raw/` tidak pernah dihapus atau diubah oleh pipeline**. Dari folder proyek (PowerShell):

```powershell
Remove-Item -Recurse -Force data\dataset                       # hasil split train/val/test + manifest
Get-ChildItem train\outputs -Force | Remove-Item -Recurse -Force   # .pth, .onnx, .tflite, varian presisi, state QAT
Get-ChildItem train\reports -Force | Remove-Item -Recurse -Force   # metrik, evaluasi, perbandingan, dashboard
python run_all.py --dry-run                                     # periksa rencana
python run_all.py --open                                        # jalankan ulang semuanya
```

Setelah `data/dataset` dan `train/outputs` kosong, `run_all.py` otomatis menyiapkan dataset dan melatih ulang (karena tidak ada dataset dan checkpoint untuk dilewati). `data/raw_clean/` dan `data/raw_rejected/` ikut dibuat ulang oleh `prepare_dataset.py`. Training memakan waktu paling lama; hasil akhirnya tidak identik bit-per-bit dengan run sebelumnya (angka bisa bergeser sedikit), jadi tabel di bagian 7 dan 9 perlu dibaca sebagai hasil run yang tercatat di sana.

### Menjalankan tahap secara terpisah

Semua skrip menerima `--arch mobilenet_v3_small` (satu-satunya arsitektur, juga default).

```powershell
python dataset/prepare_dataset.py
python train/train_model.py --arch mobilenet_v3_small [--device cpu|cuda] [--stage1-epochs N --stage2-epochs N]
python train/calibrate.py --arch mobilenet_v3_small
python train/export_onnx.py --arch mobilenet_v3_small
python train/convert_tflite.py --arch mobilenet_v3_small
python train/evaluate_model.py --arch mobilenet_v3_small --format all [--provider cuda]
python train/compare_results.py --arch mobilenet_v3_small
python train/export_onnx_precisions.py --arch mobilenet_v3_small [--provider cuda]
python train/qat_train.py --arch mobilenet_v3_small                    # opsional, lihat bagian 7
python train/finalize_int8.py
python train/build_dashboard.py
```

Uji cepat (**bukan** hasil penelitian): `python train/train_model.py --stage1-epochs 1 --stage2-epochs 0 --batch-size 8`. Opsi `--no-pretrained` hanya untuk eksperimen offline.

Checkpoint, kalibrasi, dan ekspor terikat pada arsitekturnya; skrip menolak checkpoint dengan `--arch` yang tidak cocok. Jangan memasangkan `.pth`, `.onnx`, dan `.tflite` dari training yang berbeda.

## 6. Training, kalibrasi, dan evaluasi

### Training (`train/train_model.py`)

Parameter di `config.py`: gambar **224×224 RGB**, batch `16`, seed `42`. Recipe dua tahap:

| Aspek | Pengaturan |
|---|---|
| Tahap 1 | maks 15 epoch, AdamW lr `1e-3`, hanya head; backbone beku |
| Tahap 2 | maks 40 epoch, **seluruh backbone dibuka** (BatchNorm tetap beku), lr diskriminatif: backbone `1e-4`, head `3e-4` |
| Optimizer / jadwal | AdamW (weight decay `1e-2`), warmup 1 epoch lalu cosine decay per langkah, gradient clipping 5,0 |
| EMA bobot | decay `0,998`; validasi dan checkpoint memakai bobot EMA |
| Loss | cross-entropy + label smoothing `0,1` + class weight (default); `--loss focal` untuk focal loss (γ=2) |
| Regularisasi batch | MixUp (α 0,2) atau CutMix (α 1,0) dengan peluang `0,5` per batch |
| Augmentasi `train` | RandomResizedCrop (scale 0,6–1), flip horizontal + vertikal (0,2), rotasi 25°, ColorJitter, RandAugment (2 op, magnitudo 7), RandomErasing (0,25) |
| Early stopping | patience 5 (tahap 1) dan 10 (tahap 2) pada val macro-F1 |

Checkpoint final dipilih dari **val macro-F1 tertinggi** (seri → val loss terendah) antar tahap, bukan epoch terakhir. Loss validasi tetap cross-entropy biasa tanpa smoothing agar mencerminkan distribusi val. Kode recipe ada di `recipe.py`. `training_history.csv` mencatat `val_macro_f1`, recall per kelas, dan learning rate (backbone dan head) tiap epoch. Pada batch MixUp/CutMix, `train_accuracy` dihitung terhadap label dominan, jadi lebih rendah dari akurasi sebenarnya.

TTA (rata-rata prediksi gambar yang dibalik) sengaja **tidak** dipakai: model mobile menjalankan satu kali inferensi, sehingga TTA hanya di evaluasi akan melaporkan angka yang tidak sama dengan model yang dikirim.

### Kalibrasi dan ambang confidence (`train/calibrate.py`, hanya val)

*Temperature scaling* ditambah ambang confidence terendah yang mencapai selective accuracy ≥ `CALIBRATION_TARGET_ACCURACY` (0,95) dengan coverage ≥ 0,5. Hasilnya di `reports/<arch>/calibration.json` (terikat sha256 checkpoint) dan `outputs/<arch>/labels.json`. Bila tidak ada ambang yang memenuhi target, `confidence_threshold` bernilai `null` dan penolakan berbasis ambang **tidak boleh dipakai**. Ambang adalah heuristik: softmax tidak menjamin gambar di luar distribusi (mis. serangga lain) ditolak.

### Evaluasi (`train/evaluate_model.py`)

Dijalankan pada test set untuk `.pth`, `.onnx`, dan `.tflite`. Laporan per arsitektur di `train/reports/<arch>/`:

| Berkas | Isi |
|---|---|
| `training_history.csv`, `training_loss.png`, `training_accuracy.png` | loss/accuracy per epoch |
| `training_summary.json` | provenance: perangkat, seed, versi, checkpoint |
| `onnx_export.json`, `tflite_export.json` | validasi ekspor, selisih output antar format, layout input TFLite, checksum |
| `evaluation_pth/`, `evaluation_onnx/`, `evaluation_tflite/` | `*_metrics.json`, classification report, confusion matrix, prediksi per sampel |
| `prediction_parity.json`, `model_comparison.csv` | kesepakatan antar format; tabel ringkas |
| `calibration.json` | temperature dan ambang |

**Metrik berorientasi tujuan** (dengan CI bootstrap 95%, `*_ci95_low/high`): `recall_<kelas>`, `negative_false_positive_rate` (bukan hama dikira hama), `pest_missed_as_negative_rate` (**hama dikira bukan hama**, kesalahan paling merugikan), ECE dan NLL. Dengan test set kecil, CI lebar adalah informasi, bukan gangguan.

**Gerbang parity:** `convert_tflite.py` menguji ONNX↔TFLite pada gambar **val nyata** (default 100) dan `evaluate_model.py` menguji kesepakatan argmax antar format. Di bawah `MIN_PARITY_AGREEMENT` (0,99) proses **gagal** (exit non-zero) dan TFLite dihapus.

**Latensi** hanya waktu inferensi pada perangkat evaluasi (tanpa decode/resize); bukan FPS atau latensi HP. Evaluasi di ponsel target tetap diperlukan.

## 7. Varian presisi ONNX (fp32 / fp16 / fp8 / int8 / int16 / int32)

`python train/export_onnx_precisions.py` membuat dan mengevaluasi varian di `train/outputs/<arch>/onnx_precisions/<arch>_<presisi>.onnx`; hasilnya di `train/reports/onnx_precision_comparison.{csv,json}`. Input dan output semua varian tetap **float32** (`image` NCHW 0..255, `probabilities` [1,4]) dengan normalisasi di dalam model, jadi kode aplikasi tidak berubah antar varian.

Label di dashboard menunjukkan asal tiap varian: `fp32 (acuan)` = ekspor langsung; `fp16 (konversi)` = bobot diubah ke float16; `int8 (PTQ)` atau `int8 (QAT)` = metode yang terpilih untuk int8; `int16 (PTQ)`; `fp8 (PTQ, bobot)` dan `int32 (PTQ, bobot)` = kuantisasi pasca-training pada bobot saja. QAT hanya dipakai untuk int8.

- **fp32**: salinan ONNX acuan.
- **fp16**: bobot dan operasi float16 (`keep_io_types=True`).
- **int8**: satu file per model, `<arch>_int8.onnx`. Int8 selalu dibuat lewat PTQ atau QAT; untuk tiap model, kandidat dibandingkan pada akurasi **val** dan yang tertinggi dipakai (`finalize_int8.py`):
  - **PTQ**: kuantisasi pasca-training statis format QDQ (bobot per-channel, aktivasi int8), dikalibrasi dengan 200 gambar val. Bila kuantisasi penuh menurunkan akurasi val > 2 poin, dipakai **int8 campuran**: konvolusi paling sensitif (diukur satu per satu pada gambar val di luar set kalibrasi) dibiarkan float32 sampai akurasi val kembali dalam 2 poin dari fp32, maksimal 30 lapisan. Urutan lapisan ditentukan dari selisih probabilitas keluaran terhadap fp32 saat satu lapisan dikuantisasi (bukan dari akurasi pada sedikit gambar, yang terlalu kasar).
  - **QAT** (`train/qat_train.py`): fine-tune 6 epoch dengan simulasi kuantisasi (bobot per-channel int8 simetris, aktivasi uint8 per-tensor, BatchNorm beku, lr 5e-5 cosine, observer aktif 3 epoch pertama); epoch dipilih dari val macro-F1. Dijalankan otomatis bila int8 PTQ turun > 2 poin pada val.
  - Kandidat yang tidak terpilih disimpan di `onnx_precisions/alt/` dengan baris `int8_alt_ptq` / `int8_alt_qat` di csv/json. Setelah `export_onnx_precisions.py` atau `qat_train.py` dijalankan manual, jalankan `finalize_int8.py` lagi (`run_all.py` sudah melakukannya).
- **int16**: kuantisasi statis QDQ 16-bit, kalibrasi sama dengan int8. Model dinaikkan ke **opset 21** agar Q/DQ 16-bit memakai operator ONNX standar, bukan domain `com.microsoft`.
- **int16 vs fp16 (ukuran):** int16 **pasti tidak lebih kecil dari fp16**. Keduanya 2 byte per bobot; int16 (QDQ) masih menambah ratusan simpul Quantize/DequantizeLinear, scale per-channel, dan zero-point, sehingga file sedikit lebih besar (mis. 3,11 MB vs 2,94 MB). Ini bukan kesalahan QAT: int16 dibuat dengan PTQ statis, QAT hanya dipakai untuk int8. Manfaat int16 adalah akurasi aktivasi, bukan ukuran.
- **fp8** (E4M3FN): **hanya bobot** Conv/Gemm yang disimpan fp8 per-channel (1 byte per bobot) dan didekuantisasi lewat `DequantizeLinear` (opset 19); aktivasi tetap float32 karena ONNX Runtime CPU tidak punya kernel Conv fp8. Ukuran sekitar 2,3 MB (lebih kecil dari fp16, lebih besar dari int8 karena bias dan metadata). Tanpa kalibrasi; akurasi dinilai dari test set seperti varian lain.
- **int32**: **hanya bobot**, per-channel (4 byte per bobot) lewat `DequantizeLinear`; aktivasi tetap float32 karena `QuantizeLinear` ONNX tidak punya keluaran int32. Varian ini **pembanding saja**: ukurannya sekitar 5,9 MB (>= fp32 karena ada scale tambahan), tidak mempercepat, dan hasilnya praktis identik dengan fp32.
- fp8 dan int32 adalah kuantisasi bobot saja, jadi **tidak setara** dengan int8/int16 (yang juga mengkuantisasi aktivasi). Dukungan fp8 di runtime mobile belum tentu ada; ukur di perangkat target.

> Angka akurasi, ukuran, dan latensi tiap presisi dihasilkan oleh pipeline; baca dari `train/reports/onnx_precision_comparison.csv` atau dashboard. Ringkasan run 2026-12-10 ada di bagian 9.

**Temuan int8 (MobileNetV3-Small):** PTQ int8 penuh runtuh (val 28%). Penyebabnya sudah diperiksa (run 2026-12-10): **bobot int8 per-channel tidak merusak akurasi** (val 96,8% sama dengan fp32), tetapi kuantisasi **aktivasi per-tensor 8-bit** merusak keluaran konvolusi awal. Pada stem (`features.0`) dan `features.3`, sekitar 17–19% kanal keluaran punya rentang kurang dari 1/127 rentang tensor, sehingga terkuantisasi menjadi nol. Mengganti metode kalibrasi (MinMax, Percentile 99,99, Entropy; simetris atau asimetris) tidak membantu (val 33–57%), dan membatasi kuantisasi hanya ke operator Conv pun tetap 38%. Dengan batas lama (15 lapisan, urutan dari akurasi 50 gambar) PTQ campuran hanya mencapai val 89% dan QAT 6 epoch (lr `5e-5`) sekitar 85%. Setelah urutan lapisan memakai selisih probabilitas dan batas dinaikkan ke 30, **12 lapisan awal tetap float32** sudah cukup: val 95% (fp32 96%), test 92,8% (fp32 93,3%), file 2,01 MB, latensi median CPU 7,2 ms (fp32 5,1 ms). Hasil ini diulang pada training penuh run 2026-12-10 (12 lapisan float32 yang sama, jadi QAT tidak dijalankan); `run_all.py` hanya memakainya bila PTQ campuran masih di luar toleransi. Pemilihan PTQ vs QAT memakai akurasi val.

**Catatan teknis ekspor QAT (bila hasil direproduksi):**

- Ekspor otomatis PyTorch ke ONNX tidak menghasilkan bobot int8 yang benar, jadi `qat_train.py` mengekspor sendiri: bobot Conv/Linear (sudah dilipat dengan BatchNorm) disimpan sebagai int8 berskala hasil QAT, aktivasi memakai pasangan QuantizeLinear/DequantizeLinear.
- Observer PyTorch memberi **zero-point bobot tidak nol (±127) pada sebagian kanal**, sedangkan kernel int8 ONNX Runtime (`QLinearConv`) mensyaratkan zero-point bobot seragam. Kanal itu dikuantisasi ulang ke grid simetris (53 kanal pada run sebelumnya).
- Graf ONNX mentah (bobot float pada grid int8) yang dijalankan dengan optimasi graf ONNX Runtime bawaan memberi akurasi sekitar 31% pada test set, sedangkan tanpa optimasi normal. Penyebabnya belum diselidiki; model final (bobot int8 sungguhan) berjalan benar dengan optimasi bawaan.
- Kecocokan argmax ONNX int8 QAT dengan model fake-quant PyTorch-nya 94–96% pada 100 gambar val.

Catatan latensi: angka di CPU laptop **tidak mewakili** HP. int16 lebih lambat di sini; kemungkinan CPU ONNX Runtime tidak punya jalur cepat untuk 16-bit, tetapi penyebabnya belum diverifikasi. Ukur ulang pada perangkat target (CPU, GPU, atau NNAPI); dukungan fp16 dan int16 di Android bergantung pada backend.

## 8. Dashboard

```powershell
python train/build_dashboard.py     # hasil: train/reports/dashboard.html (satu berkas HTML mandiri, tanpa internet)
```

Dashboard dibangun dari isi laporan, bukan daftar tertanam, sehingga dapat dipakai ulang untuk model, kelas, dan mesin lain:

| Bagian | Isi |
|---|---|
| Lingkungan pengujian | CPU, core, RAM, GPU, OS, versi Python/PyTorch/ONNX Runtime, perangkat tiap tahap (CPU atau GPU) |
| 1. Perbandingan | Akurasi, macro-F1, kesalahan penting, recall per kelas (dengan CI 95%), ukuran, latensi; filter format `.pth` / `.onnx` / `.tflite` |
| 2. Proses training | Kurva loss dan macro-F1 per epoch, ringkasan training |
| 3. Detail per model | Confusion matrix, laporan per kelas, kalibrasi |
| 4. Ekspor dan parity | Selisih output antar format (hanya bila datanya ada) |
| 5. Varian presisi | Akurasi, ukuran, latensi tiap presisi (hanya bila ada `onnx_precision_comparison.json`) |
| Catatan dan batasan | Dibangkitkan dari data (tumpang tindih CI, perangkat latensi, dst.) |

Opsi:

```powershell
python train/build_dashboard.py --primary-format onnx                        # format tampilan awal
python train/build_dashboard.py --title "Laptop B" --reports-dir D:/laporan_B --output D:/dashboard_B.html
```

- Arsitektur, kelas, format, dan bagian opsional (parity, presisi) mengikuti **laporan yang ada**; format yang tidak lengkap di semua model disembunyikan.
- Spesifikasi mesin dibaca dari `machine` di tiap `*_metrics.json` (dicatat otomatis oleh evaluasi baru). Laporan lama tanpa catatan itu memakai mesin yang membangun dashboard dan diberi label; model yang belum tercatat disebutkan namanya.
- Untuk membandingkan dua laptop: jalankan `run_all.py` di masing-masing laptop, lalu bangun dashboard dengan `--reports-dir` dan `--output` berbeda.
- Mode terang/gelap, tombol **Tabel** pada tiap grafik, dan tooltip tersedia.

## 9. Hasil eksperimen

Hasil run 2026-12-10 (CPU AMD Ryzen AI 7 350, Windows 11, Python 3.12.10, PyTorch 2.15.0+cpu, ONNX Runtime 1.26.0; split 3040/652/652; test 652 gambar). Seluruh angka dibangkitkan pipeline dan dapat dilihat di `train/reports/<arch>/evaluation_*/`, `onnx_precision_comparison.csv`, dan `dashboard.html`.

**Training:** 44 epoch (tahap 2 berhenti lebih awal), checkpoint terbaik di epoch 19 tahap fine-tuning, val akurasi 96,17% dan val macro-F1 0,9617.

**Format (test):** `.pth`, `.onnx`, dan `.tflite` menghasilkan prediksi yang sama: akurasi **93,25%** (CI 95% 91,4–95,1%), macro-F1 0,9325, bukan hama dikira hama (FPR) 11,7%, **hama terlewat 0,8%**. Ukuran ONNX 5,83 MB, TFLite 5,84 MB; latensi median CPU ONNX 3,0 ms, TFLite 28,6 ms.

**Varian presisi ONNX (test, ONNX Runtime CPU):**

| Presisi | Ukuran (MB) | Akurasi | Latensi median (ms) |
|---|---|---|---|
| fp32 | 5,83 | 93,25% | 5,1 |
| fp16 | 2,94 | 93,10% | 5,4 |
| fp8 (bobot saja) | 2,33 | 92,18% | 21,0 |
| int8 (PTQ campuran, 12 lapisan float32) | 2,01 | 92,79% | 7,2 |
| int16 | 3,11 | 93,25% | 15,9 |
| int32 (bobot saja) | 5,88 | 93,25% | 12,0 |

Latensi fp32 tercatat 3,0 ms pada evaluasi format (`evaluation_onnx`) dan 5,1 ms pada tabel presisi: dua pengukuran terpisah pada CPU laptop yang sama bisa berbeda, jadi bandingkan latensi hanya di dalam satu tabel. fp8 dan int32 mengkuantisasi bobot saja, jadi latensinya tidak sebanding.

Hal yang perlu tetap diperhatikan saat menafsirkan hasil:

- Latensi diukur di CPU laptop tanpa preprocessing; ukur ulang di perangkat Android target.
- Ambang confidence belum diuji pada gambar "bukan hama" di luar distribusi (serangga atau objek lain yang tidak ada di dataset).
- Test set kecil membuat CI 95% lebar; selisih kecil antar run bukan bukti perbaikan.

## 10. Integrasi Android / Flutter

**Model untuk mobile:** `train/outputs/<arch>/<arch>.tflite` (FP32), atau varian ONNX di `onnx_precisions/` untuk ONNX Runtime Mobile. Kontrak input/output sama untuk semua presisi.

- Warna **RGB** (bukan BGR); resize bilinear ke **224×224**.
- Input **float32**, tiap kanal **0–255** (bukan 0–1): normalisasi sudah ada **di dalam graph**. Jangan menormalisasi ulang `(pixel/255 - mean)/std` di aplikasi.
- ONNX: input **NCHW** `[1,3,224,224]`. TFLite biasanya **NHWC** `[1,224,224,3]`, tetapi **periksa** `layout` di `train/reports/<arch>/tflite_export.json`; jangan mengasumsikannya.
- Output: 4 probabilitas float `[1,4]`; pilih `argmax` dan cocokkan dengan tabel kelas di bagian 4.
- fp16/fp8/int8/int16 hanya dipakai setelah **dievaluasi pada perangkat target**; lihat bagian 7.
- Penolakan prediksi (opsional): baca `temperature` dan `confidence_threshold` dari bagian `calibration` di `labels.json` (atau `calibration.json`). Hitung `p_kal = softmax(log(p)/T)`; bila `max(p_kal) < confidence_threshold` tampilkan "tidak yakin". Output model sendiri tetap probabilitas **tanpa** T. Bila `confidence_threshold` null, jangan menolak berbasis ambang.

```text
image RGB -> resize bilinear 224x224 -> Float32 [1,224,224,3] (0..255)
-> TFLite interpreter.run -> float32[1,4] -> argmax -> label 0..3
```

## 11. Troubleshooting

| Gejala | Penyebab / tindakan |
|---|---|
| `.pth` tidak ada | Training belum dilakukan atau gagal; pastikan dataset empat kelas ada. Jalankan `python run_all.py --arch <arch>`. |
| ONNX tidak ada | Jalankan `python train/export_onnx.py --arch <arch>` setelah ada `.pth`. |
| Gagal ekspor TFLite | Pastikan Python ≥ 3.12 dan `requirements.txt` terpasang; baca error `onnx2tf`. Bila parity melebihi toleransi `0.02`, konversi ditolak agar model menyimpang tidak dipakai. |
| `ImportError: DLL load failed while importing _pywrap_litert_interpreter_wrapper` (Windows) | `ai-edge-litert` butuh `VCRUNTIME140_THREADS.dll` dari Microsoft Visual C++ Redistributable 14.40 ke atas. Pasang *VC++ Redistributable x64* terbaru dari situs Microsoft. |
| `--provider cuda` error "CUDAExecutionProvider tidak tersedia" | `onnxruntime-gpu` belum terpasang atau tidak cocok dengan CUDA/cuDNN; lihat bagian 3 dan `python check_environment.py`. |
| Dashboard menyebut "belum tercatat" untuk mesin | Evaluasi dijalankan sebelum pencatatan mesin ada; jalankan ulang `python train/evaluate_model.py --arch <arch>`. |
| Int8 hasilnya sangat rendah | Kuantisasi aktivasi merusak konvolusi awal (lihat bagian 7). `export_onnx_precisions.py` otomatis membuat int8 campuran (lapisan sensitif tetap float32); QAT dijalankan `run_all.py` hanya bila PTQ campuran masih turun > 2 poin pada val (`--qat auto`). |
| Model lama `.keras` | Tidak dapat diubah menjadi `.pth` yang identik hanya dengan mengganti ekstensi; di sini model **dilatih ulang** dengan PyTorch. |
| Setelah mengganti checkpoint | Jalankan ulang kalibrasi, ekspor, dan evaluasi (`run_all.py` melakukan semuanya). |
| Dataset hilang setelah `--prepare` | `prepare_dataset.py` membuat ulang `data/raw_clean` dan `data/dataset`; pastikan `data/raw` lengkap sebelum `--prepare`. |

## 12. Pengujian dan batasan

```powershell
python -m pytest -q      # 27 pengujian
```

Pengujian mencakup kontrak model (input/output, normalisasi di dalam graph), arsitektur, kebocoran data, dan kalibrasi/metrik. Pengujian **belum** mencakup skrip presisi/QAT, `run_all.py`, dan dashboard; skrip-skrip itu divalidasi dengan menjalankannya pada data nyata.

Batasan yang perlu diketahui:

- Seluruh angka latensi berasal dari **CPU laptop**, bukan HP; jalur **GPU NVIDIA belum diuji**.
- Test set hanya 652 sampel dari distribusi yang sama dengan data latih; performa pada foto lapangan yang berbeda bisa lebih rendah.
- Kelas `bukan_hama` belum diuji pada objek di luar distribusi.
- QAT hanya dicoba 6 epoch; QAT yang lebih lama untuk MobileNetV3-Small belum dicoba.
- Penyebab anomali optimasi graf ONNX Runtime pada graf QAT mentah dan lambatnya int16 di CPU belum diselidiki.

## Sumber teknis

- TorchVision models: https://docs.pytorch.org/vision/stable/models.html
- ONNX-to-TFLite (`onnx2tf`): https://pypi.org/project/onnx2tf/
- ONNX Runtime: https://onnxruntime.ai/
