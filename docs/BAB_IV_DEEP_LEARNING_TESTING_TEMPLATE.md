# Template Narasi BAB IV - Pelatihan dan Evaluasi CNN

## Dataset

Dataset pada penelitian ini terdiri dari empat kelas, yaitu `penggerek_batang`, `walang_sangit`, `wereng_batang_cokelat`, dan `tidak_ada_hama`. Jumlah data yang digunakan adalah 1000 citra pada data latih, 213 citra pada data validasi, dan 213 citra pada data uji. Data latih telah melalui proses augmentasi untuk meningkatkan variasi citra dan membantu model mengenali variasi kondisi lapangan.

## Skenario Pelatihan

Penelitian ini menggunakan dua skenario pelatihan, yaitu V1 dan V2. V1 digunakan sebagai standard training, sedangkan V2 digunakan sebagai optimized training. V1 menggunakan augmentasi standar dan CrossEntropyLoss, sedangkan V2 menggunakan strategi optimasi berupa augmentasi lebih kuat, Focal Loss, class weight, Exponential Moving Average, dan MixUp ringan.

## Evaluasi

Model dilatih menggunakan empat kelas. Namun, evaluasi utama pada laporan difokuskan pada tiga kelas hama, yaitu `penggerek_batang`, `walang_sangit`, dan `wereng_batang_cokelat`. Kelas `tidak_ada_hama` tetap digunakan sebagai kelas kontrol dalam proses pelatihan dan evaluasi internal untuk membantu model membedakan citra yang tidak mengandung hama.

## Konversi Model

Model terbaik dikonversi ke format TensorFlow Lite agar dapat dijalankan pada aplikasi Flutter. Format konversi yang disiapkan meliputi FP32, FP16, dynamic range quantization, dan full INT8. Untuk implementasi mobile, model FP16 direkomendasikan karena memiliki ukuran lebih kecil dibanding FP32 dengan akurasi yang umumnya masih mendekati model asli.
