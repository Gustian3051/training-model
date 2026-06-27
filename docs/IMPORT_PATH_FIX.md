# Import Path Fix

Perbaikan ini menambahkan root project ke `sys.path` pada script utama di folder `src/` sehingga import berikut dapat berjalan saat script dipanggil langsung:

```python
from configs.config import ...
from src.common import ...
```

Script yang dipatch:

- `src/train_v1_standard.py`
- `src/train_v2_optimized.py`
- `src/evaluate_models.py`
- `src/convert_to_tflite.py`
- `src/benchmark_v1_vs_v2.py`

Cara menjalankan dari root project:

```powershell
python src/train_v1_standard.py
python src/train_v2_optimized.py
python src/evaluate_models.py
python src/benchmark_v1_vs_v2.py
```

Alternatif:

```powershell
python -m src.train_v1_standard
```
