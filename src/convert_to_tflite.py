from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import time
from pathlib import Path

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import Sequence

import numpy as np
import torch

from PIL import Image
from torchvision import transforms

from configs.config import CLASS_NAMES, DATASET_DIR, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, OUTPUT_ROOT
from src.common import build_model, load_checkpoint_state, normalize_model_name, save_json, save_labels


# =========================================================
# PyTorch -> ONNX -> TensorFlow SavedModel -> TFLite
# Fokus deployment Flutter biasanya MobileNetV3-Small.
# EfficientNet-B0 dan ShuffleNetV2 tetap bisa dicoba untuk pembanding ukuran/latensi.
# =========================================================

PIP_NAME_BY_IMPORT = {
    "tf_keras": "tf-keras",
    "onnx_graphsurgeon": "onnx_graphsurgeon",
    "sng4onnx": "sng4onnx",
    "onnxslim": "onnxslim",
    "ai_edge_litert": "ai-edge-litert",
    "onnxsim": "onnxsim",
    "onnxruntime": "onnxruntime",
    "onnx": "onnx",
    "tensorflow": "tensorflow",
    "onnx2tf": "onnx2tf",
}

NVIDIA_EXTRA_INDEX = "--extra-index-url https://pypi.ngc.nvidia.com"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default="auto",
        help=(
            "Path checkpoint .pth. Gunakan auto/best untuk otomatis mengambil "
            "checkpoint terbaik dari training_summary.csv sesuai --model-name."
        ),
    )
    p.add_argument("--model-name", default="mobilenetv3_small", help="Arsitektur target ketika --checkpoint auto/best.")
    p.add_argument(
        "--training-summary",
        default=str(OUTPUT_ROOT / "v2_optimized" / "training_summary.csv"),
        help="CSV ringkasan training yang berisi best_checkpoint. Dipakai saat --checkpoint auto/best.",
    )
    p.add_argument("--dataset-dir", default=str(DATASET_DIR / "train"), help="Folder representative dataset; bisa train atau val.")
    p.add_argument("--output-dir", default=str(OUTPUT_ROOT / "exported_models"))
    p.add_argument("--img-size", type=int, default=IMG_SIZE)
    p.add_argument("--representative-limit", type=int, default=100)
    p.add_argument("--skip-int8", action="store_true")
    p.add_argument(
        "--disable-onnx2tf-local-test-data",
        action="store_true",
        help=(
            "Matikan patch sample data lokal onnx2tf. Default script memakai sample lokal "
            "agar onnx2tf tidak perlu download test image internal yang sering memicu error np.load/allow_pickle."
        ),
    )
    return p.parse_args()


def load_model(checkpoint: Path, model_name: str):
    state, meta = load_checkpoint_state(checkpoint)
    class_names = meta.get("class_names", CLASS_NAMES)
    model_name = normalize_model_name(meta.get("model_name", model_name))
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, model_name, class_names, meta


def _path_from_training_summary(raw_path: str, summary_path: Path) -> Path:
    """Resolve path dari training_summary.csv.

    Di Windows biasanya path sudah absolut, misalnya D:/project/.../model.pth.
    Jika path relatif, dicoba relatif terhadap folder training_summary.csv.
    """
    raw = str(raw_path).strip().strip('"').strip("'")
    p = Path(raw)
    if p.is_file():
        return p
    rel = summary_path.parent / raw
    if rel.is_file():
        return rel
    return p


def _float_or_negative(value) -> float:
    try:
        return float(value)
    except Exception:
        return -1.0


def resolve_checkpoint(checkpoint_arg: str, model_name: str, training_summary: Path) -> Path:
    """Ambil checkpoint manual atau otomatis memilih .pth terbaik per arsitektur.

    Mode auto/best dipakai agar konversi TFLite tidak salah mengambil final checkpoint.
    Prioritas:
    1. training_summary.csv kolom best_checkpoint untuk arsitektur yang sesuai --model-name.
    2. Scan OUTPUT_ROOT/**/*best*<model_name>*.pth.
    """
    arg = str(checkpoint_arg).strip()
    if arg.lower() not in {"auto", "best", ""}:
        path = Path(arg)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
        return path

    target_model = normalize_model_name(model_name)
    candidates = []

    if training_summary.is_file():
        with training_summary.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_model = normalize_model_name(row.get("model_name", row.get("architecture", "")))
                ckpt_raw = row.get("best_checkpoint", "")
                if not ckpt_raw:
                    continue
                ckpt = _path_from_training_summary(ckpt_raw, training_summary)
                # Jika kolom model_name tidak ada, fallback deteksi dari nama/path checkpoint.
                ckpt_text = str(ckpt).lower().replace("-", "_")
                model_matches = row_model == target_model or target_model in ckpt_text
                if model_matches and ckpt.is_file():
                    score = max(
                        _float_or_negative(row.get("best_fine_f1")),
                        _float_or_negative(row.get("best_val_f1")),
                        _float_or_negative(row.get("f1_macro")),
                    )
                    candidates.append((score, ckpt))

    if not candidates:
        pattern = f"**/*best*{target_model}*.pth"
        for ckpt in OUTPUT_ROOT.glob(pattern):
            if ckpt.is_file():
                candidates.append((-1.0, ckpt))

    if not candidates:
        raise FileNotFoundError(
            "Checkpoint terbaik tidak ditemukan. Pilihan:\n"
            f"1) Pastikan training_summary.csv ada: {training_summary}\n"
            f"2) Pastikan ada file best checkpoint untuk model: {target_model}\n"
            "3) Atau jalankan manual: python src/convert_to_tflite.py --checkpoint \"path\\to\\model_best.pth\""
        )

    # Skor F1 tertinggi dipilih. Jika skor tidak ada, nama path menjadi penentu stabil.
    chosen = sorted(candidates, key=lambda x: (x[0], str(x[1])), reverse=True)[0][1]
    print(f"Selected best checkpoint for TFLite export: {chosen}")
    return chosen


def install_hint_for_missing_import(import_name: str) -> str:
    """Buat instruksi install yang sesuai untuk dependency onnx2tf."""
    pip_name = PIP_NAME_BY_IMPORT.get(import_name, import_name.replace("_", "-"))
    if import_name == "onnx_graphsurgeon":
        return (
            "python -m pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com"
        )
    return f"python -m pip install {pip_name}"


def require_python_package(import_name: str, pip_name: str | None = None):
    """Import dependency dengan pesan error yang langsung bisa ditindaklanjuti."""
    try:
        return importlib.import_module(import_name)
    except ModuleNotFoundError as e:
        missing = e.name or import_name
        install_name = pip_name or PIP_NAME_BY_IMPORT.get(missing, missing.replace("_", "-"))
        quick_install = install_hint_for_missing_import(missing)
        raise RuntimeError(
            f"Dependency TFLite belum lengkap: modul '{missing}' tidak ditemukan.\n\n"
            "Perbaikan lengkap yang disarankan:\n"
            "  python -m pip install -r requirements-tflite.txt\n\n"
            "Perbaikan cepat untuk modul yang hilang:\n"
            f"  {quick_install}\n\n"
            "Catatan paket pip penting:\n"
            "  - import tf_keras -> pip package tf-keras\n"
            "  - import onnx_graphsurgeon -> pip package onnx_graphsurgeon dengan NVIDIA extra index\n"
            f"  - package terdeteksi untuk modul ini: {install_name}\n"
        ) from e


def build_onnx2tf_local_test_data(paths: Sequence[Path] | None, img_size: int, max_items: int = 20) -> np.ndarray:
    """Buat sample NHWC float32 lokal untuk onnx2tf.

    onnx2tf 1.x pada input 4D RGB mencoba memanggil download_test_image_data().
    Pada beberapa environment Windows/notebook, hasil download tersebut tidak terbaca
    sebagai file .npy valid sehingga muncul error:
    "This file contains pickled (object) data".

    Sample lokal ini dipakai hanya untuk validasi/shape-estimation internal onnx2tf,
    bukan untuk training. Nilainya dibuat pada rentang 0..1 sesuai ekspektasi onnx2tf.
    """
    arrays: list[np.ndarray] = []
    if paths:
        for path in list(paths)[:max_items]:
            try:
                image = Image.open(path).convert("RGB").resize((img_size, img_size))
                arr = np.asarray(image, dtype=np.float32) / 255.0
                arrays.append(arr)
            except Exception:
                continue

    # Minimal 1 batch diperlukan. Dibuat 20 sample agar kompatibel dengan limit internal onnx2tf.
    if not arrays:
        rng = np.random.default_rng(0)
        arrays = [rng.random((img_size, img_size, 3), dtype=np.float32) for _ in range(max_items)]

    while len(arrays) < max_items:
        arrays.append(arrays[len(arrays) % len(arrays)].copy())

    data = np.stack(arrays[:max_items], axis=0).astype(np.float32)
    return np.clip(data, 0.0, 1.0)


def import_onnx2tf_convert(local_test_data: np.ndarray | None = None):
    """Import onnx2tf.convert dan patch sample data internal bila diperlukan."""
    try:
        import onnx2tf.onnx2tf as onnx2tf_impl
        if local_test_data is not None:
            local_test_data = np.asarray(local_test_data, dtype=np.float32)

            def _download_test_image_data_local() -> np.ndarray:
                return local_test_data.copy()

            # Patch global function yang dipakai langsung oleh convert().
            onnx2tf_impl.download_test_image_data = _download_test_image_data_local
            print(
                "onnx2tf local test data enabled:",
                f"shape={tuple(local_test_data.shape)}, dtype={local_test_data.dtype}",
            )
        return onnx2tf_impl.convert
    except ModuleNotFoundError as e:
        missing = e.name or "unknown"
        if missing == "onnx2tf":
            raise RuntimeError(
                "onnx2tf belum terinstall. Jalankan:\n"
                "  python -m pip install -r requirements-tflite.txt\n"
                "atau:\n"
                "  python -m pip install onnx2tf>=1.26.3,<1.29.0"
            ) from e

        quick_install = install_hint_for_missing_import(missing)
        extra_note = ""
        if missing == "tf_keras":
            extra_note = "\nCatatan: nama paket pip untuk modul tf_keras adalah tf-keras."
        elif missing == "onnx_graphsurgeon":
            extra_note = (
                "\nCatatan: onnx_graphsurgeon biasanya perlu NVIDIA extra index, "
                "karena itu gunakan perintah install cepat di bawah."
            )
        elif missing == "ai_edge_litert":
            extra_note = "\nCatatan: nama paket pip untuk modul ai_edge_litert adalah ai-edge-litert."

        raise RuntimeError(
            f"onnx2tf sudah terinstall, tetapi dependency '{missing}' belum ada.\n\n"
            "Perbaikan lengkap yang disarankan:\n"
            "  python -m pip install -r requirements-tflite.txt\n\n"
            "Perbaikan cepat untuk dependency yang hilang:\n"
            f"  {quick_install}\n"
            f"{extra_note}"
        ) from e
    except ValueError as e:
        if "pickled" in str(e).lower() or "allow_pickle" in str(e).lower():
            raise RuntimeError(
                "onnx2tf gagal membaca test image internal. Script ini seharusnya memakai sample data lokal.\n"
                "Pastikan argumen --disable-onnx2tf-local-test-data TIDAK digunakan, lalu jalankan ulang.\n"
                "Jika masih gagal, install ulang dependency convert:\n"
                "  python -m pip install -r requirements-tflite.txt"
            ) from e
        raise
    except Exception as e:
        raise RuntimeError(
            "onnx2tf terinstall, tetapi gagal di-import. Biasanya karena kombinasi versi "
            "TensorFlow/Keras/ONNX dependency belum cocok.\n"
            "Coba jalankan ulang dependency TFLite lengkap:\n"
            "  python -m pip install -r requirements-tflite.txt\n"
            "Jika masih gagal, gunakan Python 3.10/3.11 dan onnx2tf versi 1.26.3 sampai 1.28.x."
        ) from e

def list_images(dataset_dir: Path, limit: int):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = [p for p in dataset_dir.rglob("*") if p.suffix.lower() in exts]
    paths = sorted(paths)[:limit]
    if not paths:
        raise FileNotFoundError(f"Representative images tidak ditemukan di {dataset_dir}")
    return paths


def preprocess_fp32(path: Path, img_size: int):
    image = Image.open(path).convert("RGB").resize((img_size, img_size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.expand_dims(arr, axis=0).astype(np.float32)


def representative_dataset(paths, img_size: int):
    for p in paths:
        yield [preprocess_fp32(p, img_size)]


def evaluate_tflite_quick(tflite_path: Path, sample_path: Path, img_size: int):
    tf = require_python_package("tensorflow", "tensorflow")

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    x = preprocess_fp32(sample_path, img_size)
    dtype = input_details[0]["dtype"]
    if dtype in (np.int8, np.uint8):
        scale, zero_point = input_details[0]["quantization"]
        x = x / scale + zero_point
        x = x.astype(dtype)
    else:
        x = x.astype(dtype)
    interpreter.set_tensor(input_details[0]["index"], x)
    t0 = time.perf_counter()
    interpreter.invoke()
    ms = (time.perf_counter() - t0) * 1000
    y = interpreter.get_tensor(output_details[0]["index"])
    return {"latency_ms_single_sample": ms, "output_shape": list(y.shape), "input_dtype": str(dtype)}




def is_valid_saved_model(path: Path) -> bool:
    """Cek apakah folder benar-benar berisi TensorFlow SavedModel."""
    path = Path(path)
    return path.is_dir() and ((path / "saved_model.pb").is_file() or (path / "saved_model.pbtxt").is_file())


def find_saved_model_dir(*roots: Path) -> Path | None:
    """Cari saved_model.pb secara rekursif setelah onnx2tf selesai.

    Beberapa versi onnx2tf dapat menaruh output di folder berbeda dari yang kita kira,
    atau gagal menyimpan SavedModel tetapi tidak melempar exception keras. Karena itu
    script tidak boleh langsung mengasumsikan output_folder_path pasti valid.
    """
    seen: set[Path] = set()
    for root in roots:
        root = Path(root)
        if root in seen:
            continue
        seen.add(root)
        if is_valid_saved_model(root):
            return root
        if root.exists():
            for pb in root.rglob("saved_model.pb"):
                candidate = pb.parent
                if is_valid_saved_model(candidate):
                    return candidate
            for pbtxt in root.rglob("saved_model.pbtxt"):
                candidate = pbtxt.parent
                if is_valid_saved_model(candidate):
                    return candidate
    return None


def make_tflite_converter(tf, source, label: str):
    """Buat TFLiteConverter dari SavedModel jika ada, jika tidak dari Keras model.

    source bisa Path SavedModel atau object tf_keras.Model hasil return onnx2tf.convert().
    """
    if isinstance(source, (str, Path)):
        source_path = Path(source)
        if is_valid_saved_model(source_path):
            return tf.lite.TFLiteConverter.from_saved_model(str(source_path))
        raise FileNotFoundError(f"SavedModel tidak valid untuk {label}: {source_path}")

    # Fallback penting untuk kasus onnx2tf gagal menulis saved_model.pb tetapi tetap
    # mengembalikan model Keras yang valid.
    try:
        return tf.lite.TFLiteConverter.from_keras_model(source)
    except Exception as e:
        raise RuntimeError(
            "SavedModel tidak terbentuk dan fallback TFLiteConverter.from_keras_model() juga gagal.\n"
            "Ini biasanya karena onnx2tf gagal membuat model TensorFlow yang valid.\n"
            "Coba jalankan ulang dengan dependency convert yang bersih atau gunakan --skip-int8 dulu.\n"
            f"Detail fallback error: {e}"
        ) from e

def main():
    args = parse_args()
    checkpoint = resolve_checkpoint(args.checkpoint, args.model_name, Path(args.training_summary))
    out = Path(args.output_dir) / checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)

    model, model_name, class_names, meta = load_model(checkpoint, args.model_name)
    if model_name != "mobilenetv3_small":
        print("INFO: Untuk Flutter, MobileNetV3-Small biasanya paling ringan. Model lain tetap diekspor untuk pembanding jika converter mendukung.")

    save_labels(class_names, out)

    # TorchScript trace sanity.
    dummy = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.inference_mode():
        _ = model(dummy)

    onnx_path = out / f"{checkpoint.stem}.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )
    print("ONNX saved:", onnx_path)

    # Optional simplify.
    try:
        import onnx
        from onnxsim import simplify

        onnx_model = onnx.load(str(onnx_path))
        simplified, ok = simplify(onnx_model)
        if ok:
            onnx.save(simplified, str(onnx_path))
            print("ONNX simplified.")
    except Exception as e:
        print("ONNX simplify skipped:", e)

    representative_paths = list_images(Path(args.dataset_dir), args.representative_limit)

    # ONNX -> TF -> TFLite.
    # Error dependency sengaja dibuat eksplisit, karena onnx2tf sering membutuhkan
    # dependency tambahan seperti tf_keras, onnx_graphsurgeon, sng4onnx, onnxslim, dan ai_edge_litert.
    # Patch local_test_data mencegah onnx2tf mendownload sample image internal yang kadang
    # gagal dibaca oleh np.load dan memunculkan error allow_pickle/pickled object.
    local_test_data = None if args.disable_onnx2tf_local_test_data else build_onnx2tf_local_test_data(
        representative_paths,
        args.img_size,
        max_items=20,
    )
    convert = import_onnx2tf_convert(local_test_data=local_test_data)

    tf_dir = out / "saved_model"
    try:
        # output_signaturedefs=True memaksa jalur ExportArchive pada onnx2tf,
        # sehingga peluang saved_model.pb terbentuk lebih tinggi pada TensorFlow/Keras terbaru.
        converted_tf_model = convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(tf_dir),
            output_signaturedefs=True,
            copy_onnx_input_output_names_to_tflite=True,
            non_verbose=True,
        )
    except ValueError as e:
        if "pickled" in str(e).lower() or "allow_pickle" in str(e).lower():
            raise RuntimeError(
                "onnx2tf gagal pada sample image internal/download_test_image_data.\n"
                "Script sudah menyiapkan sample data lokal; pastikan kamu TIDAK memakai "
                "--disable-onnx2tf-local-test-data.\n"
                "Jalankan ulang command convert biasa:\n"
                "  python src\\convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small "
                "--dataset-dir \"D:\\project\\cnn_training\\dataset\\train\""
            ) from e
        raise

    tf = require_python_package("tensorflow", "tensorflow")

    exported = []

    saved_model_dir = find_saved_model_dir(tf_dir, out)
    if saved_model_dir is not None:
        converter_source = saved_model_dir
        print("SavedModel detected:", saved_model_dir)
    else:
        converter_source = converted_tf_model
        print(
            "WARNING: saved_model.pb tidak ditemukan di output onnx2tf. "
            "Fallback dipakai: TFLiteConverter.from_keras_model(converted_tf_model)."
        )

    converter = make_tflite_converter(tf, converter_source, "FP32")
    tflite_fp32 = converter.convert()
    fp32_path = out / f"{checkpoint.stem}_fp32.tflite"
    fp32_path.write_bytes(tflite_fp32)
    exported.append(fp32_path)

    converter = make_tflite_converter(tf, converter_source, "FP16")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    fp16_path = out / f"{checkpoint.stem}_fp16.tflite"
    fp16_path.write_bytes(tflite_fp16)
    exported.append(fp16_path)

    converter = make_tflite_converter(tf, converter_source, "dynamic range")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    dynamic_path = out / f"{checkpoint.stem}_dynamic_range.tflite"
    dynamic_path.write_bytes(converter.convert())
    exported.append(dynamic_path)

    if not args.skip_int8:
        converter = make_tflite_converter(tf, converter_source, "full INT8")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: representative_dataset(representative_paths, args.img_size)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        int8_path = out / f"{checkpoint.stem}_full_int8.tflite"
        int8_path.write_bytes(converter.convert())
        exported.append(int8_path)

    sample = representative_paths[0]
    rows = []
    for p in exported:
        try:
            quick = evaluate_tflite_quick(p, sample, args.img_size)
        except Exception as e:
            quick = {"error": str(e)}
        rows.append({
            "file": str(p),
            "size_mb": p.stat().st_size / (1024 * 1024),
            **quick,
        })
    save_json({
        "checkpoint": str(checkpoint),
        "model_name": model_name,
        "class_names": class_names,
        "preprocessing": {
            "resize": [args.img_size, args.img_size],
            "rescale": "pixel / 255.0",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "note": "Flutter FP32/FP16 preprocessing harus sama dengan konfigurasi ini.",
        },
        "exports": rows,
    }, out / "export_summary.json")

    print("Export selesai:")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
