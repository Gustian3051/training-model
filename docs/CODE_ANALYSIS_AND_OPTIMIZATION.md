# Analisis Kode Lama dan Optimasi CNN

## Temuan dari Notebook Lama

1. **V1 dan V2 terlalu mirip**  
   Notebook `v1_train.ipynb` dan `v2_train.ipynb` sama-sama sudah memakai teknik yang cukup advanced seperti Focal Loss, AMP, gradient accumulation, Cosine LR, dan EMA. Akibatnya, V1 kurang layak disebut standard baseline.

2. **Urutan label berisiko berubah**  
   `torchvision.datasets.ImageFolder` secara default mengurutkan folder class berdasarkan alfabet. Dengan class:

   ```text
   penggerek_batang
   walang_sangit
   wereng_batang_cokelat
   tidak_ada_hama
   ```

   urutan alfabet bisa berbeda dari urutan label yang diinginkan. Ini berbahaya untuk deployment Flutter/TFLite karena index output model dapat salah diinterpretasikan.

3. **Evaluasi masih menampilkan 4 class penuh**  
   Untuk kebutuhan laporan, user meminta evaluasi hanya mencantumkan 3 class hama. Kelas `tidak_ada_hama` sebaiknya tetap dipakai dalam training tetapi tidak ditampilkan sebagai fokus utama evaluasi.

4. **V2 memakai CLAHE pada validation**  
   Jika CLAHE dipakai pada validation/test tetapi tidak diterapkan di Flutter, maka hasil evaluasi tidak sepenuhnya mewakili kondisi deployment. Karena itu CLAHE dipindahkan hanya sebagai augmentasi acak di training V2.

5. **Convert notebook banyak duplikasi**  
   Notebook convert lama berisi blok panjang berulang untuk beberapa model. Versi baru dibuat satu script berbasis argument agar lebih mudah dipakai ulang.

## Desain Baru

### V1 Standard Training

V1 sekarang dibuat sebagai baseline:

- CrossEntropyLoss.
- Augmentasi standar.
- Freeze backbone + fine-tuning bertahap.
- Tanpa EMA.
- Tanpa MixUp.
- Tanpa Focal Loss.
- Tanpa CLAHE wajib.

### V2 Optimized Training

V2 sebagai peningkatan:

- Focal Loss + class weight.
- EMA.
- MixUp ringan.
- Random CLAHE hanya pada training.
- RandomErasing.
- Fine-tuning layer lebih luas.
- Gradient accumulation.

## Evaluasi 3 Class

Model tetap memprediksi 4 class, tetapi laporan utama hanya memuat:

```text
penggerek_batang
walang_sangit
wereng_batang_cokelat
```

Output `tidak_ada_hama` tetap dicatat pada:

```text
classification_report_full_4class.csv
confusion_matrix_full_4class.csv
confusion_matrix_3class_with_other_prediction.csv
```

Dengan cara ini, laporan utama tetap fokus pada 3 hama tanpa menyembunyikan kemungkinan model salah memprediksi hama sebagai `tidak_ada_hama`.

## Rekomendasi Untuk Skripsi

Tuliskan bahwa:

> Pelatihan model dilakukan menggunakan empat kelas, yaitu tiga kelas hama utama dan satu kelas kontrol `tidak_ada_hama`. Namun, evaluasi utama pada laporan difokuskan pada tiga kelas hama karena tujuan sistem adalah mengklasifikasikan jenis hama padi. Kelas `tidak_ada_hama` tetap digunakan pada pelatihan untuk membantu model mengenali kondisi non-hama dan mengurangi kesalahan klasifikasi pada citra yang tidak mengandung hama.

## Catatan Deployment Flutter

Untuk model FP32/FP16 TFLite, preprocessing Flutter harus sama:

1. Resize gambar ke `224 x 224`.
2. Pixel dibagi `255.0`.
3. Normalisasi ImageNet:
   - mean = `[0.485, 0.456, 0.406]`
   - std = `[0.229, 0.224, 0.225]`

Jika preprocessing Flutter berbeda, confidence dan label model bisa berubah.
