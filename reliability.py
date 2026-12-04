"""Metrik keandalan (numpy saja): CI bootstrap, kalibrasi temperature, ambang confidence.

Model mengeluarkan probabilitas softmax; log(p) sama dengan logit sampai konstanta,
sehingga temperature scaling bisa diterapkan pada output format apa pun (pth/onnx/tflite):
    p_kalibrasi = softmax(log(p) / T)
"""
from __future__ import annotations
import numpy as np

EPS = 1e-12


def softmax_t(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = np.log(np.clip(probs, EPS, 1.0)) / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax_t(probs, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], EPS, 1.0))))


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Grid search 1-D atas T yang meminimalkan NLL (tanpa scipy)."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(10.0), 400))
    return float(grid[int(np.argmin([nll(probs, y_true, t) for t in grid]))])


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def choose_threshold(conf: np.ndarray, correct: np.ndarray, target_accuracy: float,
                     min_coverage: float) -> dict:
    """Ambang TERENDAH (coverage terbesar) dengan selective accuracy >= target.

    Return dict(threshold=None) bila tidak ada ambang yang memenuhi.
    """
    best = None
    for thr in np.unique(conf):  # naik: ambang rendah dicoba lebih dulu
        accepted = conf >= thr
        coverage = float(accepted.mean())
        if coverage < min_coverage:
            break
        acc = float(correct[accepted].mean())
        if acc >= target_accuracy:
            best = dict(threshold=float(thr), coverage=coverage, selective_accuracy=acc)
            break
    return best or dict(threshold=None, coverage=None, selective_accuracy=None)


def confusion(y_true: np.ndarray, preds: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y_true * k + preds, minlength=k * k).reshape(k, k)


def scalar_metrics(cm: np.ndarray, names: list[str], neg_idx: int) -> dict:
    """Metrik datar dari confusion matrix (baris = aktual, kolom = prediksi)."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    recall = np.divide(tp, support, out=np.full_like(tp, np.nan), where=support > 0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    out = {'accuracy': float(tp.sum() / cm.sum()), 'macro_f1': float(f1.mean())}
    for i, name in enumerate(names):
        out[f'recall_{name}'] = float(recall[i])
    pest = [i for i in range(len(names)) if i != neg_idx]
    # Bukan hama yang dikira hama (alarm palsu).
    neg_total = support[neg_idx]
    out['negative_false_positive_rate'] = float(cm[neg_idx, pest].sum() / neg_total) if neg_total else float('nan')
    # Hama yang dikira bukan hama (terlewat).
    pest_total = support[pest].sum()
    out['pest_missed_as_negative_rate'] = float(cm[pest, neg_idx].sum() / pest_total) if pest_total else float('nan')
    return out


def bootstrap_ci(y_true: np.ndarray, preds: np.ndarray, names: list[str], neg_idx: int,
                 n_boot: int = 1000, seed: int = 42) -> dict:
    """Interval kepercayaan 95% (percentile bootstrap) untuk metrik utama."""
    rng = np.random.default_rng(seed)
    n, k = len(y_true), len(names)
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for key, val in scalar_metrics(confusion(y_true[idx], preds[idx], k), names, neg_idx).items():
            samples.setdefault(key, []).append(val)
    out = {}
    for key, vals in samples.items():
        arr = np.asarray(vals, dtype=float)
        if np.isnan(arr).all():
            out[f'{key}_ci95_low'] = out[f'{key}_ci95_high'] = None
        else:
            out[f'{key}_ci95_low'] = float(np.nanpercentile(arr, 2.5))
            out[f'{key}_ci95_high'] = float(np.nanpercentile(arr, 97.5))
    out['bootstrap_samples'] = n_boot
    return out


def nan_to_none(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}
