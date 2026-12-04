"""Tetapkan SATU varian int8 final per arsitektur (nama `<arch>_int8.onnx`).

Aturan pemilihan: akurasi VAL tertinggi di antara kandidat int8 (PTQ dan, bila ada, QAT);
test set tidak dipakai. Kandidat yang tidak terpilih dipindah ke onnx_precisions/alt/
dan barisnya di onnx_precision_comparison.{csv,json} diberi nama int8_alt_ptq / int8_alt_qat.
Idempoten: bila sudah difinalkan, tidak ada yang berubah.
Catatan: PTQ dikalibrasi/diseleksi memakai sebagian gambar val, jadi sedikit diuntungkan pada pembandingan ini.

    python train/finalize_int8.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import config
from common import image_raw_nchw, split_files

ARCHS = ['mobilenet_v3_small', 'shufflenet_v2_x1_0', 'efficientnet_b0']
REPORTS = Path(__file__).resolve().parent / 'reports'
OUTPUTS = Path(__file__).resolve().parent / 'outputs'


def val_acc(path, raws, y):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return float(np.mean(np.array([s.run(None, {'image': r})[0][0].argmax() for r in raws]) == y))


def main():
    cmp_json = REPORTS / 'onnx_precision_comparison.json'
    rows = json.loads(cmp_json.read_text(encoding='utf-8'))
    paths, y = split_files(config.DATASET_DIR, 'val'); y = np.array(y)
    raws = [image_raw_nchw(p) for p in paths]
    choices = {}
    for arch in ARCHS:
        d = OUTPUTS / arch / 'onnx_precisions'
        ptq, qat = d / f'{arch}_int8.onnx', d / f'{arch}_int8_qat.onnx'
        if not qat.is_file():
            choices[arch] = ('PTQ', None, None); continue       # sudah final atau hanya PTQ
        a_ptq, a_qat = val_acc(ptq, raws, y), val_acc(qat, raws, y)
        best = 'QAT' if a_qat > a_ptq else 'PTQ'
        print(f'{arch}: val PTQ={a_ptq:.4f} QAT={a_qat:.4f} -> {best}')
        alt = d / 'alt'; alt.mkdir(exist_ok=True)
        rep = REPORTS / arch
        for stale in (alt / f'{arch}_int8_ptq.onnx', alt / f'{arch}_int8_qat.onnx'):
            stale.unlink(missing_ok=True)                       # sisa penjalanan sebelumnya
        for stale in (rep / 'evaluation_onnx_int8_alt_ptq', rep / 'evaluation_onnx_int8_alt_qat'):
            shutil.rmtree(stale, ignore_errors=True)
        if best == 'QAT':
            shutil.move(str(ptq), alt / f'{arch}_int8_ptq.onnx')
            shutil.move(str(qat), ptq)
            shutil.move(str(rep / 'evaluation_onnx_int8'), rep / 'evaluation_onnx_int8_alt_ptq')
            shutil.move(str(rep / 'evaluation_onnx_int8_qat'), rep / 'evaluation_onnx_int8')
            new = {'int8': 'int8_alt_ptq', 'int8_qat': 'int8'}
        else:
            shutil.move(str(qat), alt / f'{arch}_int8_qat.onnx')
            shutil.move(str(rep / 'evaluation_onnx_int8_qat'), rep / 'evaluation_onnx_int8_alt_qat')
            new = {'int8_qat': 'int8_alt_qat'}
        for r in rows:
            if r['arch'] == arch and r['precision'] in new:
                r['precision'] = new[r['precision']]
                r['file'] = str(ptq if r['precision'] == 'int8' else alt / Path(r['file']).name.replace('_int8_qat', '_int8_qat').replace(f'{arch}_int8.onnx', f'{arch}_int8_ptq.onnx'))
        for r in rows:
            if r['arch'] == arch and r['precision'] == 'int8':
                r['int8_method'] = best
        choices[arch] = (best, a_ptq, a_qat)
    for r in rows:
        r.setdefault('int8_method', 'PTQ') if r['precision'] == 'int8' else None
    cmp_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame(rows).to_csv(REPORTS / 'onnx_precision_comparison.csv', index=False)
    print('int8 final:', {a: c[0] for a, c in choices.items()})


if __name__ == '__main__':
    main()
