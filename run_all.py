"""Satu perintah: cek spesifikasi mesin -> dataset -> training -> ekspor -> evaluasi -> varian presisi -> dashboard.

    python run_all.py                         # MobileNetV3-Small, perangkat otomatis (GPU NVIDIA bila ada)
    python run_all.py --dry-run               # tampilkan rencana langkah tanpa menjalankan
    python run_all.py --provider cuda         # evaluasi ONNX di GPU NVIDIA (butuh onnxruntime-gpu)

Perilaku bawaan yang aman:
  * Training DILEWATI bila checkpoint .pth sudah ada (pakai --retrain untuk melatih ulang).
  * Dataset DILEWATI bila data/dataset sudah ada (pakai --prepare untuk membuat ulang dari data/raw).
  * QAT dijalankan otomatis hanya bila int8 PTQ-nya turun > 2 poin pada VAL
    (--qat never|auto|all). Bila state QAT sudah tersimpan, hanya diekspor ulang (cepat).
  * Varian int8 final dipilih dari akurasi val (train/finalize_int8.py); test set tidak dipakai memilih.
Langkah yang gagal menghentikan proses dan ditampilkan di ringkasan akhir.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

PY = sys.executable
steps: list[dict] = []


def run(title: str, script: str, *args: str, dry: bool = False, optional: bool = False) -> bool:
    cmd = [PY, str(ROOT / script), *args]
    line = f"{script} {' '.join(args)}".strip()
    print(f"\n>>> [{len(steps) + 1}] {title}\n    {line}", flush=True)
    rec = {'title': title, 'command': line, 'status': 'dry-run' if dry else 'running', 'seconds': 0.0}
    steps.append(rec)
    if dry:
        return True
    t0 = time.perf_counter()
    code = subprocess.run(cmd, cwd=ROOT).returncode
    rec['seconds'] = round(time.perf_counter() - t0, 1)
    rec['status'] = 'ok' if code == 0 else ('gagal (opsional)' if optional else 'GAGAL')
    if code != 0:
        print(f"    !! langkah gagal (exit {code})", flush=True)
    return code == 0 or optional


def needs_qat(arch: str) -> bool:
    """Ya bila int8 PTQ turun > toleransi pada VAL (bukan test), atau QAT sudah pernah dipilih."""
    path = ROOT / 'train' / 'reports' / 'onnx_precision_comparison.json'
    if not path.is_file():
        return False
    for r in json.loads(path.read_text(encoding='utf-8')):
        sel = r.get('int8_selection') or {}
        if r['arch'] == arch and r['precision'] == 'int8' and 'val_acc_final' in sel:
            return sel['val_acc_fp32'] - sel['val_acc_final'] > sel.get('tolerance', 0.02)
    return False


def finish(args, ok: bool, started: float) -> int:
    total = round(time.perf_counter() - started, 1)
    print('\n' + '=' * 60 + '\nRINGKASAN')
    for i, s in enumerate(steps, 1):
        print(f"{i:>2}. {s['status']:<17} {s['seconds']:>8.1f} s  {s['title']}")
    print(f"Total: {total} s" + ('' if ok else '  | BERHENTI di langkah gagal'))
    if not args.dry_run:
        out = ROOT / 'train' / 'reports' / 'run_all_summary.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'finished': datetime.now().isoformat(timespec='seconds'), 'ok': ok,
                                   'total_seconds': total, 'args': vars(args) | {'output': str(args.output)}, 'steps': steps},
                                  indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    dash = args.output or ROOT / 'train' / 'reports' / 'dashboard.html'
    if ok and not args.dry_run and not args.no_dashboard:
        print(f'\nDashboard: {dash}')
        if args.open:
            webbrowser.open(Path(dash).as_uri())
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', nargs='+', default=['all'], help=f"Arsitektur ({', '.join(config.ARCHITECTURES)}) atau 'all'")
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='Perangkat training (default auto)')
    p.add_argument('--provider', choices=['cpu', 'cuda', 'auto'], default='cpu', help='Perangkat evaluasi ONNX (default cpu)')
    p.add_argument('--prepare', action='store_true', help='Buat ulang data/dataset dari data/raw')
    p.add_argument('--retrain', action='store_true', help='Latih ulang walau checkpoint sudah ada')
    p.add_argument('--stage1-epochs', type=int)
    p.add_argument('--stage2-epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--qat', choices=['never', 'auto', 'all'], default='auto')
    p.add_argument('--no-precisions', action='store_true', help='Lewati varian fp16/fp8/int8/int16/int32 dan QAT')
    p.add_argument('--no-dashboard', action='store_true')
    p.add_argument('--output', type=Path, help='Berkas dashboard HTML (default train/reports/dashboard.html)')
    p.add_argument('--open', action='store_true', help='Buka dashboard di browser setelah selesai')
    p.add_argument('--dry-run', action='store_true', help='Hanya tampilkan rencana')
    args = p.parse_args()

    archs = list(config.ARCHITECTURES) if 'all' in args.arch else args.arch
    bad = [a for a in archs if a not in config.ARCHITECTURES]
    if bad:
        print(f"Arsitektur tidak dikenal: {bad}. Pilihan: {list(config.ARCHITECTURES)}")
        return 2
    d = args.dry_run
    started = time.perf_counter()

    # 1. spesifikasi mesin
    if not run('Cek spesifikasi mesin dan dependensi', 'check_environment.py', dry=d):
        return finish(args, False, started)

    # 2. dataset
    # Dianggap sudah di-split bila train/val/test berisi gambar dan manifest split ada.
    have_ds = (config.DATASET_DIR / 'split_manifest.csv').is_file() and all(
        (config.DATASET_DIR / s).is_dir() and any(p.is_file() for p in (config.DATASET_DIR / s).rglob('*'))
        for s in ('train', 'val', 'test'))
    if args.prepare or not have_ds:
        if not have_ds and not (ROOT / 'data' / 'raw').is_dir():
            print('data/dataset maupun data/raw tidak ada; siapkan citra di data/raw/01..04 (lihat README).')
            return 2
        if not run('Siapkan dataset (bersihkan, split, audit)', 'dataset/prepare_dataset.py', dry=d):
            return finish(args, False, started)
    else:
        print('\n(dataset sudah di-split (train/val/test), tahap bersihkan/split/audit dilewati; pakai --prepare untuk membuat ulang)')

    # 3. per arsitektur
    for arch in archs:
        name = config.ARCHITECTURES[arch]
        a = ['--arch', arch]
        print(f'\n===== {name} ({arch}) =====')
        ckpt = ROOT / 'train' / 'outputs' / arch / f'{arch}.pth'
        if args.retrain or not ckpt.is_file():
            targs = [*a, '--device', args.device]
            for flag, val in (('--stage1-epochs', args.stage1_epochs), ('--stage2-epochs', args.stage2_epochs), ('--batch-size', args.batch_size)):
                if val is not None:
                    targs += [flag, str(val)]
            ok = run(f'{name}: training', 'train/train_model.py', *targs, dry=d)
        else:
            print(f'(checkpoint {ckpt.name} sudah ada, training dilewati; pakai --retrain)')
            ok = True
        for title, script, extra in (
                ('kalibrasi', 'train/calibrate.py', []),
                ('ekspor ONNX', 'train/export_onnx.py', []),
                ('konversi TFLite', 'train/convert_tflite.py', []),
                ('evaluasi pth/onnx/tflite', 'train/evaluate_model.py', ['--provider', args.provider]),
                ('ringkasan format', 'train/compare_results.py', [])):
            if not ok:
                break
            ok = run(f'{name}: {title}', script, *a, *extra, dry=d)
        if not ok:
            return finish(args, False, started)
    if len(archs) > 1 and not run('Perbandingan arsitektur', 'train/compare_results.py', '--arch-compare', '--format', 'tflite', dry=d):
        return finish(args, False, started)

    # 4. varian presisi
    if not args.no_precisions:
        if not run('Varian presisi ONNX (fp32/fp16/fp8/int8/int16/int32) + evaluasi', 'train/export_onnx_precisions.py',
                   '--arch', 'all' if len(archs) == len(config.ARCHITECTURES) else archs[0], '--provider', args.provider, dry=d):
            return finish(args, False, started)
        if len(archs) not in (1, len(config.ARCHITECTURES)):       # export_onnx_precisions menerima satu arch atau all
            for extra_arch in archs[1:]:
                if not run(f'Presisi ONNX: {extra_arch}', 'train/export_onnx_precisions.py', '--arch', extra_arch, '--provider', args.provider, dry=d):
                    return finish(args, False, started)
        for arch in archs:
            state = ROOT / 'train' / 'outputs' / arch / 'qat' / f'{arch}_qat_state.pt'
            want = args.qat == 'all' or (args.qat == 'auto' and (state.is_file() or needs_qat(arch)))
            if not want:
                continue
            extra = ['--export-only'] if state.is_file() else []
            if not run(f'{config.ARCHITECTURES[arch]}: QAT int8' + (' (ekspor ulang dari state)' if extra else ''),
                       'train/qat_train.py', '--arch', arch, *extra, dry=d, optional=True):
                return finish(args, False, started)
        if not run('Tetapkan int8 final per model (dari akurasi val)', 'train/finalize_int8.py', dry=d):
            return finish(args, False, started)

    # 5. dashboard
    if not args.no_dashboard:
        dargs = []   # dashboard menampilkan SEMUA arsitektur yang sudah punya laporan, bukan hanya yang baru dijalankan
        if args.output:
            dargs += ['--output', str(args.output)]
        if not run('Bangun dashboard', 'train/build_dashboard.py', *dargs, dry=d):
            return finish(args, False, started)
    return finish(args, True, started)


if __name__ == '__main__':
    raise SystemExit(main())
