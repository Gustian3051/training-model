from __future__ import annotations

import importlib
import sys
from importlib import metadata

REQUIRED = [
    ("tensorflow", "tensorflow"),
    ("tf_keras", "tf-keras"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("onnxsim", "onnxsim"),
    ("onnx_graphsurgeon", "onnx_graphsurgeon"),
    ("sng4onnx", "sng4onnx"),
    ("onnxslim", "onnxslim"),
    ("ai_edge_litert", "ai-edge-litert"),
    ("onnx2tf", "onnx2tf"),
]

EXTRA_INDEX_NOTE = "--extra-index-url https://pypi.ngc.nvidia.com"


def version_of(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def main() -> int:
    print("TFLite conversion dependency diagnostics:")
    print(f"  - python: {sys.version.split()[0]}")
    missing = []
    for import_name, pip_name in REQUIRED:
        try:
            importlib.import_module(import_name)
            print(f"  - {import_name}: OK ({version_of(pip_name)})")
        except Exception as exc:
            print(f"  - {import_name}: MISSING/ERROR -> {exc}")
            missing.append(pip_name)

    if missing:
        unique = []
        for item in missing:
            if item not in unique:
                unique.append(item)
        print("\nDependency belum lengkap. Jalankan:")
        print("  python -m pip install -r requirements-tflite.txt")
        print("\nAtau install paket yang kurang:")
        print("  python -m pip install " + " ".join(unique) + " " + EXTRA_INDEX_NOTE)
        print("\nCatatan: dependency onnx_graphsurgeon biasanya membutuhkan NVIDIA extra index.")
        return 1

    print("\nSemua dependency konversi TFLite sudah tersedia.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
