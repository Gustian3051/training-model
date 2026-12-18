"""Galat kuantisasi bobot per format (SQNR, galat maksimum, galat relatif rata-rata).

Dihitung langsung dari bobot Conv/Gemm pada ONNX fp32, dalam float64, tanpa data gambar.
Dipakai untuk materi penjelasan presisi numerik (docs/materi_kuantisasi_presisi.md, bagian 6.1).

  python train/weight_quant_error.py [--model PATH]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config

E4M3_MAX = 448.0


def weight_tensors(model: onnx.ModelProto) -> list[tuple[str, np.ndarray]]:
    inits = {t.name: t for t in model.graph.initializer}
    out = []
    for node in model.graph.node:
        if node.op_type in ('Conv', 'Gemm', 'MatMul') and len(node.input) > 1 and node.input[1] in inits:
            out.append((node.name, numpy_helper.to_array(inits[node.input[1]]).astype(np.float64)))
    return out


def per_channel_int(w: np.ndarray, limit: int) -> np.ndarray:
    """Simetris, satu skala per kanal keluaran (axis 0), sama dengan yang dipakai pipeline."""
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(axis=1), 1e-12) / limit
    q = np.clip(np.round(flat / scale[:, None]), -limit, limit)
    return (q * scale[:, None]).reshape(w.shape)


def per_tensor_int(w: np.ndarray, limit: int) -> np.ndarray:
    scale = max(np.abs(w).max(), 1e-12) / limit
    return np.clip(np.round(w / scale), -limit, limit) * scale


def fp8_per_channel(w: np.ndarray) -> np.ndarray:
    import ml_dtypes
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(axis=1), 1e-12) / E4M3_MAX
    q = (flat / scale[:, None]).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return (q * scale[:, None]).reshape(w.shape)


FORMATS = {
    'fp16': lambda w: w.astype(np.float16).astype(np.float64),
    'fp8 E4M3 per-channel': fp8_per_channel,
    'int8 per-tensor': lambda w: per_tensor_int(w, 127),
    'int8 per-channel': lambda w: per_channel_int(w, 127),
    'int16 per-channel': lambda w: per_channel_int(w, 32767),
    'int32 per-channel': lambda w: per_channel_int(w, 2 ** 31 - 1),
}


def evaluate(tensors, fn) -> tuple[float, float, float]:
    err2 = sig2 = max_err = 0.0
    rel = []
    for _, w in tensors:
        e = w - fn(w)
        err2 += float((e ** 2).sum())
        sig2 += float((w ** 2).sum())
        max_err = max(max_err, float(np.abs(e).max()))
        rel.append(float(np.abs(e).mean() / np.abs(w).mean()))
    return 10 * np.log10(sig2 / max(err2, 1e-300)), max_err, float(np.mean(rel))


def main() -> None:
    default = config.MODELS_DIR / 'onnx_precisions' / f'{config.ARCH}_fp32.onnx'
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, default=default)
    args = p.parse_args()
    tensors = weight_tensors(onnx.load(str(args.model)))
    print(f'{len(tensors)} tensor bobot, {sum(w.size for _, w in tensors)} parameter bobot')
    print(f'{"format":<24}{"SQNR (dB)":>11}{"galat maks":>14}{"galat rel. rata2":>18}')
    for name, fn in FORMATS.items():
        sqnr, mx, rel = evaluate(tensors, fn)
        print(f'{name:<24}{sqnr:>11.2f}{mx:>14.3e}{rel:>18.3e}')


if __name__ == '__main__':
    main()
