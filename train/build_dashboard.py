"""Bangun dashboard HTML mandiri dari laporan training/evaluasi.

Dashboard mengikuti isi laporan, bukan daftar yang tertanam di kode:
  * arsitektur  : semua yang ada di config.ARCHITECTURES dan punya <reports-dir>/<arch>/ (atau --archs)
  * kelas       : config.CLASS_MAP / config.DISPLAY_NAMES
  * format      : pth / onnx / tflite yang evaluasinya ada di SEMUA model yang ditampilkan
  * ekspor      : bagian parity muncul hanya bila berkas export/parity ada
  * presisi     : bagian muncul hanya bila onnx_precision_comparison.json ada
  * mesin       : spesifikasi yang tercatat saat evaluasi (metrics.json -> "machine");
                  laporan lama tanpa catatan itu memakai mesin saat dashboard dibangun (diberi label)
  * perangkat   : "latency_device" tiap evaluasi (CPU atau GPU (CUDA))

Jalankan ulang setelah training/evaluasi diulang:
    python train/build_dashboard.py
    python train/build_dashboard.py --primary-format onnx
    python train/build_dashboard.py --reports-dir D:/laporan_laptop_B --output D:/dashboard_B.html
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config  # noqa: E402
from common import machine_info  # noqa: E402

TEMPLATE = HERE / "dashboard_template.html"
FORMATS = ["pth", "onnx", "tflite"]
SHORT = {"mobilenet_v3_small": "MobileNetV3", "efficientnet_b0": "EfficientNet-B0", "shufflenet_v2_x1_0": "ShuffleNetV2"}
MAX_MODELS = 8  # jumlah slot warna kategorikal yang tervalidasi


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def opt_json(path: Path):
    return load_json(path) if path.is_file() else None


def available_formats(reports: Path, archs: list) -> list:
    return [f for f in FORMATS if all((reports / a / f"evaluation_{f}" / f"{f}_metrics.json").is_file() for a in archs)]


def build_model(reports: Path, arch: str, formats: list, primary: str) -> dict:
    d = reports / arch
    summary = load_json(d / "training_summary.json")
    hist = pd.read_csv(d / "training_history.csv")
    stage1 = int((hist.stage == "feature_extraction").sum())
    best_epoch = (stage1 if summary["best_stage"] == "fine_tuning" else 0) + summary["best_epoch"]
    name = config.ARCHITECTURES.get(arch, arch)

    cm = pd.read_csv(d / f"evaluation_{primary}" / f"{primary}_confusion_matrix.csv", index_col=0)
    rep = pd.read_csv(d / f"evaluation_{primary}" / f"{primary}_classification_report.csv", index_col=0)
    classes = list(config.CLASS_MAP.values())
    onnx_exp, tfl_exp, parity = (opt_json(d / "onnx_export.json"), opt_json(d / "tflite_export.json"),
                                 opt_json(d / "prediction_parity.json"))
    export = None
    if onnx_exp and tfl_exp and parity:
        export = {
            "onnx": {k: onnx_exp[k] for k in ("size_bytes", "max_abs_difference")},
            "tflite": {k: tfl_exp[k] for k in ("size_bytes", "max_abs_difference", "layout", "parity_tolerance")},
            "parity": parity,
        }
    return {
        "id": arch,
        "name": name,
        "short": SHORT.get(arch, name),
        "params": summary["parameters"],
        "epochs": len(hist),
        "stage1_epochs": stage1,
        "best_epoch": best_epoch,
        "val": {"loss": summary["best_validation_loss"], "f1": summary["best_validation_macro_f1"],
                "acc": summary["best_validation_accuracy"]},
        "history": {c: [round(float(x), 5) for x in hist[c]]
                    for c in ["train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1"]},
        "formats": {f: load_json(d / f"evaluation_{f}" / f"{f}_metrics.json") for f in formats},
        "confusion": cm.values.tolist(),
        "report": {i: {c: float(rep.loc[i, c]) for c in rep.columns} for i in classes + ["macro avg"]},
        "export": export,
        "training_env": {k: summary.get(k) for k in ("device", "platform", "python", "torch", "pretrained")},
    }


def load_precisions(reports: Path, archs: list) -> list:
    """Varian presisi ONNX (opsional): hasil train/export_onnx_precisions.py + finalize_int8.py."""
    path = reports / "onnx_precision_comparison.json"
    if not path.is_file():
        return []
    keep = ("arch", "precision", "size_mb", "accuracy", "macro_f1", "accuracy_ci95_low", "accuracy_ci95_high",
            "negative_false_positive_rate", "pest_missed_as_negative_rate", "latency_ms_median",
            "latency_ms_p95", "argmax_agreement_vs_fp32", "max_prob_diff_vs_fp32", "calibration_images",
            "int8_fp32_layers", "int8_method", "eval_device")
    return [{k: r.get(k) for k in keep} for r in load_json(path) if r["arch"] in archs]


def build_environment(models: list, formats: list) -> dict:
    """Mesin evaluasi dari metrics.json bila tercatat; bila tidak, mesin saat dashboard dibangun."""
    recorded, devices = {}, {}
    for m in models:
        for f in formats:
            met = m["formats"][f]
            devices.setdefault(f, set()).add(met.get("latency_device", "tidak tercatat"))
            if met.get("machine"):
                recorded[json.dumps(met["machine"], sort_keys=True)] = met["machine"]
    return {
        "evaluation_machines": list(recorded.values()),          # kosong => laporan lama tanpa catatan mesin
        "build_machine": machine_info(),
        "unrecorded_models": [m["name"] for m in models if any(not m["formats"][f].get("machine") for f in formats)],
        "latency_devices": {f: sorted(v) for f, v in devices.items()},
        "bootstrap_samples": models[0]["formats"][formats[0]].get("bootstrap_samples"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reports-dir", type=Path, default=HERE / "reports", help="Folder berisi <arch>/ dan onnx_precision_comparison.json")
    p.add_argument("--output", type=Path, default=None, help="Berkas HTML keluaran (default: <reports-dir>/dashboard.html)")
    p.add_argument("--archs", nargs="+", default=None, help="Arsitektur yang ditampilkan (default: semua yang punya laporan)")
    p.add_argument("--primary-format", choices=FORMATS, default=None, help="Format tampilan awal dan sumber confusion matrix (default: tflite, lalu onnx, lalu pth)")
    p.add_argument("--title", default="Dashboard Evaluasi Model — Klasifikasi Hama Padi")
    args = p.parse_args()

    reports = args.reports_dir.resolve()
    output = (args.output or reports / "dashboard.html").resolve()
    candidates = args.archs or list(config.ARCHITECTURES)
    archs = [a for a in candidates if (reports / a / "training_summary.json").is_file()]
    skipped = [a for a in candidates if a not in archs]
    if args.archs and skipped:
        print(f"Laporan tidak ada untuk: {', '.join(skipped)}", file=sys.stderr)
        return 1
    if not archs:
        print(f"Tidak ada laporan training di {reports}", file=sys.stderr)
        return 1
    if len(archs) > MAX_MODELS:
        print(f"Maksimal {MAX_MODELS} model per dashboard; pakai --archs untuk memilih.", file=sys.stderr)
        return 1
    formats = available_formats(reports, archs)
    if not formats:
        print("Tidak ada format dengan evaluasi lengkap di semua model.", file=sys.stderr)
        return 1
    primary = args.primary_format or next(f for f in ("tflite", "onnx", "pth") if f in formats)
    if primary not in formats:
        print(f"Format {primary} tidak punya evaluasi di semua model; tersedia: {formats}", file=sys.stderr)
        return 1
    for a in skipped:
        print(f"(dilewati, belum ada laporan: {a})")

    models = [build_model(reports, a, formats, primary) for a in archs]
    data = {
        "title": args.title,
        "generated": date.today().isoformat(),
        "classes": list(config.CLASS_MAP.values()),
        "class_names": {k: config.DISPLAY_NAMES.get(k, k) for k in config.CLASS_MAP.values()},
        "formats": formats,
        "primary_format": primary,
        "fine_tune_last_n": "seluruh backbone" if config.FINE_TUNE_LAST_N is None else f"{config.FINE_TUNE_LAST_N} blok terakhir",
        "models": models,
        "precisions": load_precisions(reports, archs),
        "environment": build_environment(models, formats),
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    if "__DATA__" not in html:
        print("Template tidak memuat penanda __DATA__", file=sys.stderr)
        return 1
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html.replace("__DATA__", payload).replace("__TITLE__", args.title), encoding="utf-8")
    print(f"Dashboard ditulis: {output}  ({len(models)} model, format: {', '.join(formats)}, utama: {primary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
