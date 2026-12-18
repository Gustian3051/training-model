"""Ekspor ONNX dengan beberapa presisi (fp32, fp16, fp8, int8, int16, int32) lalu evaluasi tiap varian.

Varian:
  int8  kuantisasi statis format QDQ, bobot per-channel dan aktivasi int8 (S8S8),
        opset 17 standar, dikalibrasi dari gambar VAL. Bila kuantisasi penuh merusak akurasi val,
        lapisan paling sensitif dibiarkan float32 (int8 campuran; dipilih hanya dari val).
  fp32  salinan ONNX hasil export_onnx.py (acuan).
  fp16  bobot dan operasi float16 (onnxruntime.transformers.float16); input/output
        tetap float32 sehingga kontrak mobile tidak berubah.
  int16 kuantisasi statis format QDQ, aktivasi dan bobot 16-bit, dikalibrasi dari
        gambar VAL (bukan test).
  fp8   WEIGHT-ONLY: bobot Conv/Gemm disimpan float8 E4M3FN (per-channel) + DequantizeLinear
        (opset 19); aktivasi tetap float32 (ORT CPU tidak punya kernel Conv fp8).
  int32 WEIGHT-ONLY: bobot Conv/Gemm disimpan int32 (per-channel) + DequantizeLinear; aktivasi
        tetap float32 (ONNX QuantizeLinear tidak punya keluaran int32). Pembanding saja:
        ukurannya >= fp32, tidak ada manfaat ukuran/kecepatan.

Semua varian dievaluasi pada test set yang sama dengan evaluate_model.py.
Keluaran:
  train/outputs/<arch>/onnx_precisions/<arch>_<presisi>.onnx
  train/reports/<arch>/evaluation_onnx_<presisi>/
  train/reports/onnx_precision_comparison.{csv,json}
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import config
from common import calculate_metrics, image_raw_nchw, load_calibration, make_ort_session, sha256, split_files

PRECISIONS = ['fp32', 'fp16', 'fp8', 'int8', 'int16', 'int32']


def make_fp16(src: Path, dst: Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    model = onnx.load(str(src))
    converted = convert_float_to_float16(model, keep_io_types=True)
    topo_sort(converted.graph)
    onnx.save(converted, str(dst))


def make_weight_only(src: Path, dst: Path, kind: str) -> int:
    """Kuantisasi bobot saja (fp8 E4M3FN atau int32), per-channel, lewat DequantizeLinear.

    Hanya bobot Conv/Gemm/MatMul (ndim >= 2) yang diubah; bias dan aktivasi tetap float32.
    Mengembalikan jumlah tensor bobot yang diubah.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper, version_converter
    if kind not in ('fp8', 'int32'):
        raise ValueError(kind)
    model = onnx.load(str(src))
    if kind == 'fp8':  # DequantizeLinear dengan tipe float8 baru ada di opset 20
        model = version_converter.convert_version(model, 20)
    inits = {t.name: t for t in model.graph.initializer}
    dq_nodes, new_inits, replaced = [], [], set()
    for node in model.graph.node:
        if node.op_type not in ('Conv', 'Gemm', 'MatMul') or len(node.input) < 2 or node.input[1] not in inits:
            continue
        name = node.input[1]
        if name in replaced:
            continue
        w = numpy_helper.to_array(inits[name]).astype(np.float64)
        if w.ndim < 2:
            continue
        # Conv/ConvTranspose: kanal keluaran di axis 0; Gemm (transB) dan MatMul diperlakukan per baris axis 0 juga
        flat = w.reshape(w.shape[0], -1)
        amax = np.maximum(np.abs(flat).max(axis=1), 1e-12)
        if kind == 'fp8':
            scale = (amax / 448.0).astype(np.float32)               # 448 = nilai maks E4M3FN
            q = np.clip(flat / scale.astype(np.float64)[:, None], -448.0, 448.0).reshape(w.shape)
            qt = helper.make_tensor(name + '_q', TensorProto.FLOAT8E4M3FN, list(w.shape),
                                    q.astype(np.float32).flatten().tolist())
        else:
            limit = 2 ** 31 - 1
            scale = (amax / limit).astype(np.float32)
            q = np.clip(np.rint(flat / scale.astype(np.float64)[:, None]), -limit, limit).astype(np.int32)
            qt = numpy_helper.from_array(q.reshape(w.shape), name + '_q')
        st = numpy_helper.from_array(scale, name + '_scale')
        new_inits += [qt, st]
        dq_nodes.append(helper.make_node('DequantizeLinear', [qt.name, st.name], [name + '_dq'], axis=0,
                                         name=name + '_dequant'))
        replaced.add(name)
    for node in model.graph.node:
        if node.op_type in ('Conv', 'Gemm', 'MatMul') and len(node.input) > 1 and node.input[1] in replaced:
            node.input[1] = node.input[1] + '_dq'
    kept = [t for t in model.graph.initializer if t.name not in replaced]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + new_inits)
    nodes = dq_nodes + list(model.graph.node)  # DQ tidak bergantung pada node lain; taruh di depan agar urut topologis
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, str(dst))
    return len(replaced)


def topo_sort(graph) -> None:
    """Urutkan node secara topologis (konverter fp16 menaruh Cast input di akhir)."""
    available = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {''}
    remaining = list(graph.node)
    ordered = []
    while remaining:
        progressed = False
        rest = []
        for node in remaining:
            if all(x in available for x in node.input):
                ordered.append(node)
                available.update(node.output)
                progressed = True
            else:
                rest.append(node)
        if not progressed:
            raise RuntimeError('Graf ONNX punya dependensi siklik/hilang: ' + rest[0].name)
        remaining = rest
    del graph.node[:]
    graph.node.extend(ordered)


class ValReader:
    """Pembaca data kalibrasi untuk kuantisasi statis (gambar val, dibagi rata)."""

    def __init__(self, paths: list[Path], count: int):
        step = max(1, len(paths) // count)
        self.paths = paths[::step][:count]
        self.iter = iter(self.paths)

    def get_next(self):
        path = next(self.iter, None)
        return None if path is None else {'image': image_raw_nchw(path)}

    def __len__(self):
        return len(self.paths)


def make_int8(src: Path, dst: Path, val_paths: list[Path], val_y: list[int], count: int,
              tolerance: float = 0.02, max_excluded: int = 30, scan_images: int = 50, eval_images: int = 100):
    """Kuantisasi statis QDQ S8S8, bobot per-channel, aktivasi int8 (operator Q/DQ standar sejak opset 13).

    Bila kuantisasi penuh menurunkan akurasi val lebih dari `tolerance` (umum pada MobileNetV3:
    stem dan konvolusi awal sangat sensitif), dipakai int8 CAMPURAN: konvolusi paling sensitif
    (diukur satu per satu pada gambar val yang TIDAK dipakai kalibrasi, dengan selisih probabilitas
    keluaran terhadap fp32, bukan akurasi yang terlalu kasar pada sedikit gambar) dibiarkan float32
    sampai akurasi val kembali dalam `tolerance` dari fp32 (maksimal `max_excluded` lapisan). Test set tidak pernah dipakai di sini.
    Mengembalikan (jumlah gambar kalibrasi, daftar lapisan float32, info).
    """
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    work = dst.parent / f'_{dst.stem}_pre.onnx'
    try:
        quant_pre_process(str(src), str(work), skip_symbolic_shape=True)
        source = work
    except Exception as exc:
        print('  peringatan: praproses kuantisasi dilewati:', str(exc)[:120])
        source = src
    step = max(2, len(val_paths) // count)          # kalibrasi memakai indeks kelipatan `step`
    held = [i for i in range(len(val_paths)) if i % step == 1][:eval_images]
    ev_paths = [val_paths[i] for i in held]
    ev_y = np.array([val_y[i] for i in held])

    def acc(model_path: Path) -> float:
        sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        pred = [int(sess.run(None, {'image': image_raw_nchw(p)})[0][0].argmax()) for p in ev_paths]
        return float(np.mean(np.array(pred) == ev_y))

    def quant(out: Path, n_images: int, exclude=(), only=None) -> None:
        kw = {'nodes_to_exclude': list(exclude)}
        if only is not None:
            kw['nodes_to_quantize'] = [only]
        quantize_static(str(source), str(out), ValReader(val_paths, n_images), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax,
                        extra_options={'ActivationSymmetric': True, 'WeightSymmetric': True}, **kw)

    def probs(model_path: Path, paths) -> np.ndarray:
        sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        return np.stack([sess.run(None, {'image': image_raw_nchw(p)})[0][0] for p in paths])

    scan_paths = ev_paths[:scan_images]
    base_scan = probs(src, scan_paths)
    base = acc(src)
    probe = dst.parent / f'_{dst.stem}_probe.onnx'
    quant(probe, count)
    full = acc(probe)
    excluded: list[str] = []
    info = {'val_acc_fp32': base, 'val_acc_full_int8': full, 'tolerance': tolerance}
    if full < base - tolerance:
        convs = [n.name for n in onnx.load(str(source)).graph.node if n.op_type == 'Conv']
        print(f'  int8 penuh turun ke {full:.3f} (fp32 {base:.3f}); mencari lapisan sensitif ({len(convs)} konvolusi)')
        drops = []
        for name in convs:
            try:
                quant(probe, scan_images, only=name)
                # Skor sensitivitas: rata-rata selisih mutlak probabilitas vs fp32 (halus, tidak kuantum 1/N gambar).
                drops.append((float(np.abs(probs(probe, scan_paths) - base_scan).sum(axis=1).mean()), name))
            except Exception:
                drops.append((0.0, name))
        drops.sort(reverse=True)
        info['most_sensitive'] = [(n, round(d, 4)) for d, n in drops[:5]]
        info['sensitivity_metric'] = 'mean L1 diff of output probabilities vs fp32 (single-layer quantization)'
        for d, name in drops[:max_excluded]:
            excluded.append(name)
            quant(probe, count, exclude=excluded)
            a = acc(probe)
            info['val_acc_after_exclusion'] = a
            print(f'  float32 untuk {len(excluded)} lapisan -> val acc {a:.3f}')
            if a >= base - tolerance:
                break
    quant(dst, count, exclude=excluded)
    info['val_acc_final'] = acc(dst)
    info['fp32_layers'] = excluded
    probe.unlink(missing_ok=True)
    work.unlink(missing_ok=True)
    return count, excluded, info


def make_int16(src: Path, dst: Path, val_paths: list[Path], count: int) -> int:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import onnx
    from onnx import version_converter
    work = dst.parent / f'_{dst.stem}_pre.onnx'
    # Q/DQ 16-bit standar baru ada di opset 21; di bawahnya ORT memakai domain com.microsoft
    # (operator non-standar yang belum tentu ada di build ONNX Runtime Mobile).
    up = dst.parent / f'_{dst.stem}_opset21.onnx'
    onnx.save(version_converter.convert_version(onnx.load(str(src)), 21), str(up))
    try:
        quant_pre_process(str(up), str(work), skip_symbolic_shape=True)
        source = work
    except Exception as exc:  # praproses opsional; lanjut dengan model opset 21
        print('  peringatan: praproses kuantisasi dilewati:', str(exc)[:120])
        source = up
    reader = ValReader(val_paths, count)
    quantize_static(str(source), str(dst), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt16, weight_type=QuantType.QInt16,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options={'ActivationSymmetric': True, 'WeightSymmetric': True})
    work.unlink(missing_ok=True)
    up.unlink(missing_ok=True)
    return len(reader)


def evaluate(model_path: Path, paths, y_true, calibration, out_dir: Path, name: str, threads: int,
             provider: str = 'cpu'):
    sess, device = make_ort_session(model_path, provider, threads)
    if device != 'CPU':   # pemanasan GPU
        for _ in range(3):
            sess.run(None, {'image': image_raw_nchw(paths[0])})
    probs, lat = [], []
    for raw in (image_raw_nchw(p) for p in paths):
        t0 = time.perf_counter()
        out = sess.run(None, {'image': raw})[0]
        lat.append((time.perf_counter() - t0) * 1000)
        probs.append(out[0].astype(np.float32))
    probs = np.stack(probs)
    extra = {'file_size_mb': round(model_path.stat().st_size / 1048576, 3),
             'latency_ms_mean': float(np.mean(lat)), 'latency_ms_median': float(np.median(lat)),
             'latency_ms_p95': float(np.percentile(lat, 95)), 'latency_device': device,
             'latency_excludes_preprocessing': True}
    result = calculate_metrics(y_true, probs, paths, out_dir, name, extra, calibration)
    return result, probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', choices=list(config.ARCHITECTURES) + ['all'], default='all')
    p.add_argument('--dataset', type=Path, default=config.DATASET_DIR)
    p.add_argument('--precisions', nargs='+', choices=PRECISIONS, default=PRECISIONS)
    p.add_argument('--calibration-images', type=int, default=200, help='Jumlah gambar val untuk kalibrasi int16')
    p.add_argument('--provider', choices=['cpu', 'cuda', 'auto'], default='cpu',
                   help='Perangkat evaluasi ONNX Runtime (default cpu). Pembuatan/kalibrasi int8/int16/fp8/int32 tetap CPU.')
    p.add_argument('--threads', type=int, default=config.TFLITE_NUM_THREADS)
    args = p.parse_args()
    archs = list(config.ARCHITECTURES) if args.arch == 'all' else [args.arch]
    summary = []
    for arch in archs:
        config.set_arch(arch)
        src = config.ONNX_MODEL
        if not src.is_file():
            raise SystemExit(f'ONNX fp32 belum ada: {src}. Jalankan train/export_onnx.py --arch {arch}')
        out_dir = config.MODELS_DIR / 'onnx_precisions'
        out_dir.mkdir(parents=True, exist_ok=True)
        test_paths, y_true = split_files(args.dataset.resolve(), 'test')
        val_paths, val_y = split_files(args.dataset.resolve(), 'val')
        calibration = load_calibration(config.CHECKPOINT.resolve()) if config.CHECKPOINT.is_file() else None
        base_probs = None
        if 'fp32' not in args.precisions:  # acuan untuk kolom argmax_agreement_vs_fp32 walau fp32 tidak ikut dijalankan
            _, base_probs = evaluate(src, test_paths, y_true, calibration, config.REPORTS_DIR / 'evaluation_onnx_fp32_ref',
                                     'onnx_fp32_ref', args.threads, args.provider)
            shutil.rmtree(config.REPORTS_DIR / 'evaluation_onnx_fp32_ref', ignore_errors=True)
        for prec in args.precisions:
            dst = out_dir / f'{arch}_{prec}.onnx'
            print(f'== {arch} / {prec}')
            n_cal = None
            int8_excl = int8_info = None
            if prec == 'fp32':
                shutil.copyfile(src, dst)
            elif prec == 'fp16':
                make_fp16(src, dst)
            elif prec == 'int8':
                n_cal, int8_excl, int8_info = make_int8(src, dst, val_paths, val_y, args.calibration_images)
                print('  int8: lapisan tetap float32 =', len(int8_excl), '| val acc final =', round(int8_info['val_acc_final'], 3))
            elif prec in ('fp8', 'int32'):
                print('  weight-only:', make_weight_only(src, dst, prec), 'tensor bobot dikuantisasi; aktivasi tetap float32')
            else:
                n_cal = make_int16(src, dst, val_paths, args.calibration_images)
            import onnx
            onnx.checker.check_model(str(dst))
            result, probs = evaluate(dst, test_paths, y_true, calibration,
                                     config.REPORTS_DIR / f'evaluation_onnx_{prec}', f'onnx_{prec}', args.threads, args.provider)
            if prec == 'fp32':
                base_probs = probs
            agree = None if base_probs is None else float(np.mean(base_probs.argmax(1) == probs.argmax(1)))
            maxdiff = None if base_probs is None else float(np.max(np.abs(base_probs - probs)))
            row = {'arch': arch, 'precision': prec, 'file': str(dst), 'sha256': sha256(dst),
                   'size_mb': result['file_size_mb'], 'accuracy': result['accuracy'], 'macro_f1': result['macro_f1'],
                   'accuracy_ci95_low': result['accuracy_ci95_low'], 'accuracy_ci95_high': result['accuracy_ci95_high'],
                   'negative_false_positive_rate': result['negative_false_positive_rate'],
                   'pest_missed_as_negative_rate': result['pest_missed_as_negative_rate'],
                   'latency_ms_median': result['latency_ms_median'], 'latency_ms_p95': result['latency_ms_p95'],
                   'argmax_agreement_vs_fp32': agree, 'max_prob_diff_vs_fp32': maxdiff,
                   'calibration_images': n_cal,
                   'int8_fp32_layers': int8_excl, 'int8_selection': int8_info,
                   'eval_device': result.get('latency_device')}
            summary.append(row)
            print(f"   ukuran={row['size_mb']} MB  akurasi={row['accuracy']:.4f}  F1={row['macro_f1']:.4f}  "
                  f"median={row['latency_ms_median']:.2f} ms  agree_vs_fp32={agree}")
    import pandas as pd
    reports = config.TRAIN_DIR / 'reports'
    # Gabungkan dengan hasil arsitektur lain / presisi lain yang sudah ada (jangan menimpa seluruh berkas).
    old_path = reports / 'onnx_precision_comparison.json'
    old = json.loads(old_path.read_text(encoding='utf-8')) if old_path.is_file() else []
    redone = {(r['arch'], r['precision']) for r in summary}
    redo_int8 = {r['arch'] for r in summary if r['precision'] == 'int8'}   # int8 baru membuat varian alt/QAT lama kedaluwarsa
    keep = [r for r in old if (r['arch'], r['precision']) not in redone
            and not (r['arch'] in redo_int8 and r['precision'].startswith('int8'))]
    summary = keep + summary
    pd.DataFrame(summary).to_csv(reports / 'onnx_precision_comparison.csv', index=False)
    old_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Ringkasan:', reports / 'onnx_precision_comparison.csv')


if __name__ == '__main__':
    main()
