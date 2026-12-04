"""Kalibrasi (temperature scaling) dan pilih ambang confidence HANYA dari split validation.

Test set tidak disentuh di sini; evaluate_model.py memakai hasilnya sekali pada test.
Output: reports/calibration.json (terikat ke sha256 checkpoint) dan blok `calibration` di labels.json.
Aplikasi mobile: p_kal = softmax(log(p)/T); jika max(p_kal) < confidence_threshold -> "tidak yakin".
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import config
import reliability
from common import RawPixelModel, image_raw_nchw, load_checkpoint, save_json, sha256, split_files


def main():
    config.select_arch()
    p = argparse.ArgumentParser()
    p.add_argument('--arch', choices=list(config.ARCHITECTURES), default=config.ARCH)
    p.add_argument('--dataset', type=Path, default=config.DATASET_DIR)
    p.add_argument('--checkpoint', type=Path, default=config.CHECKPOINT)
    p.add_argument('--target-accuracy', type=float, default=config.CALIBRATION_TARGET_ACCURACY,
                   help='Selective accuracy minimum pada prediksi yang diterima (val)')
    p.add_argument('--min-coverage', type=float, default=config.CALIBRATION_MIN_COVERAGE)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()

    checkpoint = args.checkpoint.resolve()
    network, _ = load_checkpoint(checkpoint)
    model = RawPixelModel(network).eval()
    paths, y_true = split_files(args.dataset.resolve(), 'val')
    y_true = np.asarray(y_true, dtype=np.int64)
    out = []
    with torch.no_grad():
        for start in range(0, len(paths), args.batch_size):
            batch = np.concatenate([image_raw_nchw(q) for q in paths[start:start + args.batch_size]])
            out.append(model(torch.from_numpy(batch)).numpy())
    probs = np.concatenate(out)

    T = reliability.fit_temperature(probs, y_true)
    preds = probs.argmax(1)
    correct = (preds == y_true).astype(float)
    cal_conf = reliability.softmax_t(probs, T).max(axis=1)
    chosen = reliability.choose_threshold(cal_conf, correct, args.target_accuracy, args.min_coverage)
    result = {
        'checkpoint_sha256': sha256(checkpoint), 'fitted_on': 'validation', 'val_samples': int(len(y_true)),
        'temperature': T, 'confidence_threshold': chosen['threshold'],
        'target_selective_accuracy': args.target_accuracy, 'min_coverage': args.min_coverage,
        'val_accuracy': float(correct.mean()),
        'val_nll_before': reliability.nll(probs, y_true), 'val_nll_after': reliability.nll(probs, y_true, T),
        'val_ece_before': reliability.expected_calibration_error(probs.max(1), correct),
        'val_ece_after': reliability.expected_calibration_error(cal_conf, correct),
        'val_coverage_at_threshold': chosen['coverage'],
        'val_selective_accuracy_at_threshold': chosen['selective_accuracy'],
        'formula': 'p_cal = softmax(log(p)/T); tolak jika max(p_cal) < confidence_threshold',
        'caveat': 'Ambang dipilih pada val sehingga optimistis; angka jujur ada di evaluasi test.',
    }
    save_json(config.CALIBRATION_JSON, result)
    labels = config.MODELS_DIR / 'labels.json'
    if labels.is_file():
        data = json.loads(labels.read_text(encoding='utf-8'))
        data['calibration'] = {'temperature': T, 'confidence_threshold': chosen['threshold']}
        save_json(labels, data)
    print(f'T={T:.3f}  ECE {result["val_ece_before"]:.4f} -> {result["val_ece_after"]:.4f}  '
          f'NLL {result["val_nll_before"]:.4f} -> {result["val_nll_after"]:.4f}')
    if chosen['threshold'] is None:
        print(f'PERINGATAN: tidak ada ambang dengan selective accuracy >= {args.target_accuracy} '
              f'dan coverage >= {args.min_coverage} pada val. Jangan pakai penolakan berbasis ambang; '
              'perbaiki model/data.')
    else:
        print(f'Ambang={chosen["threshold"]:.4f} coverage(val)={chosen["coverage"]:.3f} '
              f'selective_acc(val)={chosen["selective_accuracy"]:.3f}')
    print('Tersimpan:', config.CALIBRATION_JSON)


if __name__ == '__main__':
    main()
