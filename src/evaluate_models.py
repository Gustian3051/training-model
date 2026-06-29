from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Sequence

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from configs.config import (
    CLASS_NAMES,
    DATASET_DIR as CONFIG_DATASET_DIR,
    GPU_SAFE_BATCH_SIZE,
    GPU_SAFE_NUM_WORKERS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    OUTPUT_ROOT as CONFIG_OUTPUT_ROOT,
    REPORT_CLASS_NAMES,
)

# Paksa path mengikuti folder project aktif.
# Ini menghindari config/cache lama yang masih menunjuk ke D:\project\cnn_training.
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_ROOT = PROJECT_ROOT / "cnn_results"
from src.common import (
    FixedClassImageFolder,
    build_model,
    build_transforms,
    get_device,
    load_checkpoint_state,
    normalize_model_name,
    print_cuda_diagnostics,
    save_json,
    set_seed,
)


# =========================================================
# Evaluasi setelah training selesai
# =========================================================
# Default script ini memilih checkpoint terbaik (.pth) per arsitektur, terutama
# file yang tercatat pada training_summary.csv kolom best_checkpoint.
#
# Output evaluator sengaja dibatasi hanya untuk 3 kelas hama utama:
# - penggerek_batang
# - walang_sangit
# - wereng_batang_cokelat
#
# Catatan penting:
# Checkpoint lama masih boleh berasal dari proses training 4 kelas. Pada tahap
# evaluasi, data true class `tidak_ada_hama` diabaikan dan probabilitas/prediksi
# model hanya diambil dari 3 kelas hama utama. Dengan demikian file CSV, confusion
# matrix, ROC-AUC, AUC, dan raw prediction yang dihasilkan tidak lagi menampilkan
# class `tidak_ada_hama`.
# =========================================================


def parse_args():
    p = argparse.ArgumentParser(description="Evaluasi checkpoint CNN terbaik dan buat confusion matrix.")
    p.add_argument(
        "--checkpoint",
        nargs="*",
        default=None,
        help="Path .pth manual. Jika diisi, hanya file ini yang dievaluasi.",
    )
    p.add_argument("--dataset-dir", default=str(DATASET_DIR))
    p.add_argument(
        "--eval-version",
        choices=["v1", "v2", "both"],
        default="both",
        help="v1=evaluasi cnn_results/v1_standard, v2=evaluasi cnn_results/v2_optimized, both=evaluasi keduanya.",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Folder output. Jika kosong: v1 -> cnn_results/evaluation_v1_best, v2 -> cnn_results/evaluation_v2_best, both -> keduanya.",
    )
    p.add_argument("--model-name", default="mobilenetv3_small", help="Fallback jika metadata checkpoint lama tidak punya model_name.")
    p.add_argument("--batch-size", type=int, default=GPU_SAFE_BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=GPU_SAFE_NUM_WORKERS)
    p.add_argument("--seed", type=int, default=46)
    p.add_argument(
        "--selection",
        choices=["best", "all"],
        default="best",
        help="best=ambil .pth terbaik per arsitektur; all=evaluasi semua checkpoint yang ditemukan.",
    )
    p.add_argument(
        "--training-summary",
        default=None,
        help="CSV ringkasan training yang berisi kolom best_checkpoint dan history_path. Jika kosong, otomatis mengikuti --eval-version.",
    )
    p.add_argument(
        "--skip-training-history-plots",
        action="store_true",
        help="Lewati pembuatan grafik training history dari file history JSON.",
    )
    p.add_argument(
        "--skip-roc-plots",
        action="store_true",
        help="Lewati pembuatan ROC curve dan tabel AUC.",
    )
    return p.parse_args()




def _resolve_user_path(path_value: str | Path, default_base: Path = PROJECT_ROOT) -> Path:
    """Resolve path agar aman saat project bernama cnn-training, bukan cnn_training.

    - Relative path selalu dianggap relatif terhadap PROJECT_ROOT.
    - Absolute path lama yang mengandung cnn_results/dataset akan direbase ke PROJECT_ROOT.
    """
    p = Path(path_value)
    raw = str(path_value).replace("\\", "/")

    # Relative path: paksa relatif ke root project, bukan current working directory notebook/IDE.
    if not p.is_absolute():
        return default_base / p

    # Absolute path valid boleh dipakai.
    if p.exists():
        return p

    # Rebase path lama D:/project/cnn_training/cnn_results/... ke PROJECT_ROOT/cnn_results/...
    lowered = raw.lower()
    for marker, base in (("/cnn_results/", PROJECT_ROOT / "cnn_results"), ("cnn_results/", PROJECT_ROOT / "cnn_results"), ("/dataset/", PROJECT_ROOT / "dataset"), ("dataset/", PROJECT_ROOT / "dataset")):
        idx = lowered.find(marker)
        if idx >= 0:
            tail = raw[idx + len(marker):]
            rebased = base / Path(tail)
            return rebased

    return p

def _path_from_training_summary(raw_path: str, summary_path: Path) -> Path:
    """Ubah path checkpoint/history dari CSV menjadi path lokal yang benar.

    Training summary lama sering menyimpan absolute path seperti
    D:/project/cnn_training/cnn_results/...
    Jika project dipindah/namanya berubah menjadi cnn-training, path tersebut
    tidak valid. Fungsi ini mencari ulang bagian setelah folder cnn_results
    relatif terhadap PROJECT_ROOT/OUTPUT_ROOT.
    """
    raw = str(raw_path).strip().strip('"').strip("'")
    p = Path(raw)

    candidates: List[Path] = []
    candidates.append(p)

    # Jika path relatif di CSV.
    if not p.is_absolute():
        candidates.append(summary_path.parent / p)
        candidates.append(PROJECT_ROOT / p)

    # Ambil suffix setelah cnn_results/dataset, baik format Windows maupun POSIX.
    normalized = raw.replace("\\", "/")
    lowered = normalized.lower()
    for marker, base in (("/cnn_results/", OUTPUT_ROOT), ("cnn_results/", OUTPUT_ROOT), ("/dataset/", DATASET_DIR), ("dataset/", DATASET_DIR)):
        idx = lowered.find(marker)
        if idx != -1:
            suffix = normalized[idx + len(marker):].lstrip("/")
            candidates.append(base / PureWindowsPath(suffix))
            candidates.append(base / Path(suffix))

    # Fallback untuk file yang hanya namanya berubah lokasi, misal best_*.pth.
    name = PureWindowsPath(raw).name or p.name
    if name:
        candidates.extend(OUTPUT_ROOT.glob(f"**/{name}"))

    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue

    # Kembalikan kandidat lokal yang paling masuk akal agar pesan error mudah dibaca.
    for candidate in candidates:
        if str(candidate).startswith(str(OUTPUT_ROOT)) or str(candidate).startswith(str(PROJECT_ROOT)):
            return candidate
    return p


def _model_from_stem(stem: str) -> str:
    text = stem.lower()
    for name in ["mobilenetv3_small", "efficientnet_b0", "shufflenetv2_x1_0", "efficientnetv2_s"]:
        if name in text:
            return normalize_model_name(name)
    # Alias lama/variasi penulisan.
    if "mobile" in text and "v3" in text:
        return "mobilenetv3_small"
    if "efficientnet" in text and "b0" in text:
        return "efficientnet_b0"
    if "shuffle" in text:
        return "shufflenetv2_x1_0"
    return "unknown"


def checkpoint_info(path: Path, fallback_model_name: str = "unknown") -> Dict[str, object]:
    info: Dict[str, object] = {
        "checkpoint": str(path),
        "exists": path.is_file(),
        "architecture": normalize_model_name(fallback_model_name) if fallback_model_name != "unknown" else _model_from_stem(path.stem),
        "stage": "unknown",
        "version": "unknown",
        "best_val_f1": float("nan"),
        "checkpoint_kind": "unknown",
    }
    name = path.name.lower()
    if "best" in name:
        info["checkpoint_kind"] = "best"
    elif "final" in name:
        info["checkpoint_kind"] = "final"
    if "fine" in name:
        info["stage"] = "fine"
    elif "head" in name:
        info["stage"] = "head"

    if path.is_file():
        try:
            _, meta = load_checkpoint_state(path)
            info["architecture"] = normalize_model_name(meta.get("model_name", info["architecture"]))
            info["stage"] = meta.get("stage", info["stage"])
            info["version"] = meta.get("version", info["version"])
            if "best_val_f1" in meta:
                info["best_val_f1"] = float(meta.get("best_val_f1"))
        except Exception as exc:
            info["load_warning"] = str(exc)
    return info


def discover_checkpoints(selection: str, training_summary: Path, search_root: Path | None = None) -> List[Path]:
    """Temukan checkpoint untuk evaluasi.

    Prioritas mode best:
    1. training_summary.csv kolom best_checkpoint, karena itu hasil validasi terbaik.
    2. Scan OUTPUT_ROOT/**/*best*.pth dan pilih terbaik per arsitektur.
    3. Fallback ke final checkpoint jika tidak ada best checkpoint.
    """
    selected: List[Path] = []
    search_root = search_root or (training_summary.parent if training_summary and training_summary.parent.exists() else OUTPUT_ROOT)

    if selection == "best" and training_summary.is_file():
        df = pd.read_csv(training_summary)
        if "best_checkpoint" in df.columns:
            for _, row in df.iterrows():
                ckpt = _path_from_training_summary(row["best_checkpoint"], training_summary)
                if ckpt.is_file():
                    selected.append(ckpt)
            if selected:
                return _dedupe_paths(selected)

    patterns = ["**/*best*.pth", "**/*final*.pth"] if selection == "all" else ["**/*best*.pth"]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend(search_root.glob(pattern))
    candidates = [p for p in _dedupe_paths(candidates) if p.is_file()]

    if selection == "all":
        return sorted(candidates)

    if not candidates:
        # Fallback: final checkpoint tetap bisa dievaluasi, tetapi bukan prioritas.
        candidates = [p for p in search_root.glob("**/*final*.pth") if p.is_file()]

    if not candidates:
        return []

    infos = [checkpoint_info(p) for p in candidates]
    groups: Dict[str, List[Dict[str, object]]] = {}
    for info in infos:
        arch = str(info.get("architecture", "unknown"))
        groups.setdefault(arch, []).append(info)

    best_paths: List[Path] = []
    for arch, items in groups.items():
        def score(item: Dict[str, object]):
            # Validasi tertinggi, stage fine lebih diprioritaskan, best lebih tinggi dari final.
            f1 = item.get("best_val_f1", float("nan"))
            try:
                f1_float = float(f1)
            except Exception:
                f1_float = float("nan")
            if np.isnan(f1_float):
                f1_float = -1.0
            stage_bonus = 2 if item.get("stage") == "fine" else 1 if item.get("stage") == "head" else 0
            kind_bonus = 1 if item.get("checkpoint_kind") == "best" else 0
            return (f1_float, stage_bonus, kind_bonus, str(item.get("checkpoint")))

        chosen = sorted(items, key=score, reverse=True)[0]
        best_paths.append(Path(str(chosen["checkpoint"])))

    return sorted(_dedupe_paths(best_paths))


def _dedupe_paths(paths: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    seen = set()
    for p in paths:
        key = str(Path(p))
        if key not in seen:
            seen.add(key)
            out.append(Path(p))
    return out


def load_model_from_checkpoint(checkpoint: Path, fallback_model_name: str, class_names: Sequence[str], device: torch.device):
    state, meta = load_checkpoint_state(checkpoint)
    model_name = normalize_model_name(meta.get("model_name", fallback_model_name))
    ckpt_classes = meta.get("class_names", list(class_names))
    model = build_model(model_name, num_classes=len(ckpt_classes), pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, model_name, ckpt_classes, meta


def collect_predictions(model, loader, device):
    y_true, y_pred, y_prob = [], [], []
    total_time = 0.0
    total_images = 0
    with torch.inference_mode():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.perf_counter() - t0
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs)
            total_images += imgs.size(0)
    return np.array(y_true), np.array(y_pred), np.array(y_prob), total_time, total_images


def _safe_percent_matrix(cm: np.ndarray) -> np.ndarray:
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=np.float64), where=row_sum != 0) * 100.0


def _wrap_labels(labels: Sequence[str]) -> List[str]:
    return [str(x).replace("_", "\n") for x in labels]


def plot_confusion_matrix_blue(
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    path: Path,
    *,
    normalize_true: bool = False,
):
    """Confusion matrix gaya umum: heatmap biru, baris=True/Aktual, kolom=Prediksi.

    normalize_true=True berarti setiap baris dihitung sebagai 100%, sehingga mudah melihat
    distribusi prediksi pada setiap class aktual/true class.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _safe_percent_matrix(matrix) if normalize_true else matrix.astype(np.float64)

    fig_w = max(8, len(x_labels) * 1.65)
    fig_h = max(6, len(y_labels) * 1.35)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(data, interpolation="nearest", cmap="Blues", vmin=0)

    ax.set_title(title, fontsize=12, pad=14)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(_wrap_labels(x_labels), rotation=35, ha="right")
    ax.set_yticklabels(_wrap_labels(y_labels))
    ax.set_xlabel("Predicted Class / Kelas Prediksi", fontsize=11)
    ax.set_ylabel("True Class / Kelas Aktual", fontsize=11)

    # Grid putih tipis agar bentuk matrix mudah dibaca seperti confusion matrix umum.
    ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=1.2, color="white")
    ax.tick_params(which="minor", bottom=False, left=False)

    threshold = float(data.max()) * 0.55 if data.size and data.max() > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            raw = int(matrix[i, j])
            if normalize_true:
                text = f"{data[i, j]:.1f}%\n({raw})"
            else:
                text = str(raw)
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if data[i, j] > threshold else "black",
                fontsize=10,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Persentase per true class (%)" if normalize_true else "Jumlah data", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_outputs(
    cm: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title_prefix: str,
    base_path: Path,
):
    """Simpan CSV dan PNG confusion matrix count + normalized by true class."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    count_csv = base_path.with_name(base_path.name + "_count.csv")
    norm_csv = base_path.with_name(base_path.name + "_normalized_true_percent.csv")
    count_png = base_path.with_name(base_path.name + "_count_blue.png")
    norm_png = base_path.with_name(base_path.name + "_normalized_true_blue.png")

    pd.DataFrame(cm, index=row_labels, columns=col_labels).to_csv(count_csv)
    pd.DataFrame(_safe_percent_matrix(cm), index=row_labels, columns=col_labels).to_csv(norm_csv)
    plot_confusion_matrix_blue(cm, col_labels, row_labels, f"{title_prefix} - Count", count_png, normalize_true=False)
    plot_confusion_matrix_blue(cm, col_labels, row_labels, f"{title_prefix} - Normalized by True Class", norm_png, normalize_true=True)



def plot_roc_curve_blue(
    y_true,
    y_prob,
    labels: Sequence[int],
    class_names: Sequence[str],
    title: str,
    path: Path,
):
    """Simpan ROC curve multi-class one-vs-rest.

    Catatan: AUC = ROC-AUC dalam konteks kurva ROC. Nilai per class disimpan juga
    dalam CSV terpisah melalui compute_auc_table().
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    labels = list(labels)
    class_names = list(class_names)

    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    plotted = 0
    for label in labels:
        if label >= y_prob.shape[1]:
            continue
        y_bin = (y_true == label).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, label])
        class_auc = auc(fpr, tpr)
        name = class_names[int(label)] if int(label) < len(class_names) else str(label)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={class_auc:.4f})")
        plotted += 1

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, label="Random baseline")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    if plotted:
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "ROC curve tidak dapat dihitung\nkarena class positif/negatif tidak lengkap.", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _resolve_existing_path(raw_path, base_dir: Path | None = None) -> Path | None:
    if raw_path is None or (isinstance(raw_path, float) and np.isnan(raw_path)):
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    p = Path(text)
    if p.is_file():
        return p
    if base_dir is not None:
        rel = base_dir / p
        if rel.is_file():
            return rel
    candidates = list(OUTPUT_ROOT.glob(f"**/{p.name}"))
    return candidates[0] if candidates else None


def _flatten_history(history: Dict[str, object], model_name: str) -> pd.DataFrame:
    rows = []
    global_epoch = 0
    for stage in ["head", "fine"]:
        stage_hist = history.get(stage, {}) if isinstance(history, dict) else {}
        if not isinstance(stage_hist, dict):
            continue
        max_len = max((len(v) for v in stage_hist.values() if isinstance(v, list)), default=0)
        for i in range(max_len):
            global_epoch += 1
            row = {"model_name": model_name, "stage": stage, "stage_epoch": i + 1, "global_epoch": global_epoch}
            for key, values in stage_hist.items():
                if isinstance(values, list) and i < len(values):
                    row[key] = values[i]
            rows.append(row)
    return pd.DataFrame(rows)


def plot_training_history_for_model(history_df: pd.DataFrame, model_name: str, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    if history_df.empty:
        return saved

    def _plot_pair(y1: str, y2: str, ylabel: str, title: str, filename: str):
        cols = set(history_df.columns)
        if y1 not in cols and y2 not in cols:
            return
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        x = history_df["global_epoch"]
        if y1 in cols:
            ax.plot(x, history_df[y1], marker="o", linewidth=1.8, label=y1)
        if y2 in cols:
            ax.plot(x, history_df[y2], marker="o", linewidth=1.8, label=y2)
        # Tandai batas head/fine jika tersedia.
        if "stage" in history_df.columns and history_df["stage"].nunique() > 1:
            first_fine = history_df.loc[history_df["stage"] == "fine", "global_epoch"]
            if not first_fine.empty:
                ax.axvline(float(first_fine.min()) - 0.5, linestyle="--", linewidth=1.2, label="mulai fine-tuning")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        path = out_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    _plot_pair("train_loss", "val_loss", "Loss", f"Training History Loss - {model_name}", f"{model_name}_training_loss.png")
    _plot_pair("train_f1", "val_f1", "F1 Macro", f"Training History F1 Macro - {model_name}", f"{model_name}_training_f1.png")
    _plot_pair("train_acc", "val_acc", "Accuracy", f"Training History Accuracy - {model_name}", f"{model_name}_training_accuracy.png")

    if "lr" in history_df.columns:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        ax.plot(history_df["global_epoch"], history_df["lr"], marker="o", linewidth=1.8, label="learning_rate")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title(f"Learning Rate History - {model_name}")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"{model_name}_learning_rate.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    return saved


def save_training_history_outputs(training_summary: Path, output_dir: Path) -> pd.DataFrame:
    """Buat CSV dan grafik training history dari file *_history_*.json.

    Bisa dipanggil setelah training selesai tanpa training ulang. Untuk history lama yang
    belum menyimpan accuracy, grafik accuracy otomatis dilewati.
    """
    hist_out = output_dir / "training_history"
    hist_out.mkdir(parents=True, exist_ok=True)

    history_paths: List[Path] = []
    summary_base = training_summary.parent if training_summary else OUTPUT_ROOT
    if training_summary and training_summary.is_file():
        summary_df = pd.read_csv(training_summary)
        if "history_path" in summary_df.columns:
            for raw_path in summary_df["history_path"].dropna().tolist():
                resolved = _resolve_existing_path(raw_path, summary_base)
                if resolved is not None:
                    history_paths.append(resolved)

    if not history_paths:
        history_paths = sorted(OUTPUT_ROOT.glob("**/*_history_*.json"))

    all_rows = []
    manifest = []
    for path in _dedupe_paths(history_paths):
        try:
            with open(path, "r", encoding="utf-8") as f:
                history = json.load(f)
            model_name = _model_from_stem(path.stem)
            if model_name == "unknown":
                model_name = path.stem.replace("v2_optimized_history_", "")
            hist_df = _flatten_history(history, model_name)
            if hist_df.empty:
                manifest.append({"history_path": str(path), "model_name": model_name, "status": "empty"})
                continue
            hist_df.to_csv(hist_out / f"{model_name}_training_history.csv", index=False)
            plot_training_history_for_model(hist_df, model_name, hist_out)
            all_rows.append(hist_df)
            manifest.append({"history_path": str(path), "model_name": model_name, "status": "ok", "epochs": int(len(hist_df))})
        except Exception as exc:
            manifest.append({"history_path": str(path), "model_name": _model_from_stem(path.stem), "status": "error", "error": str(exc)})

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(hist_out / "training_history_manifest.csv", index=False)

    if not all_rows:
        return manifest_df

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(hist_out / "training_history_all_models.csv", index=False)

    # Ringkasan per model untuk tabel skripsi.
    summary_rows = []
    for model_name, grp in combined.groupby("model_name"):
        row = {"model_name": model_name, "epochs_recorded": int(len(grp))}
        for col in ["train_loss", "val_loss", "train_f1", "val_f1", "train_acc", "val_acc"]:
            if col in grp.columns:
                row[f"best_{col}" if "loss" not in col else f"min_{col}"] = float(grp[col].min() if "loss" in col else grp[col].max())
                row[f"last_{col}"] = float(grp[col].dropna().iloc[-1]) if not grp[col].dropna().empty else float("nan")
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(hist_out / "training_history_summary.csv", index=False)

    if "val_f1" in combined.columns:
        fig, ax = plt.subplots(figsize=(9.8, 5.8))
        for model_name, grp in combined.groupby("model_name"):
            ax.plot(grp["global_epoch"], grp["val_f1"], marker="o", linewidth=1.8, label=model_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation F1 Macro")
        ax.set_title("Training History Comparison - Validation F1 Macro")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(hist_out / "comparison_validation_f1.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    if "val_loss" in combined.columns:
        fig, ax = plt.subplots(figsize=(9.8, 5.8))
        for model_name, grp in combined.groupby("model_name"):
            ax.plot(grp["global_epoch"], grp["val_loss"], marker="o", linewidth=1.8, label=model_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_title("Training History Comparison - Validation Loss")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(hist_out / "comparison_validation_loss.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return manifest_df

def compute_specificity(cm: np.ndarray) -> float:
    specs = []
    total = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specs.append(tn / denom if denom > 0 else 0.0)
    return float(np.mean(specs))


def safe_log_loss(y_true, y_prob, labels):
    try:
        return float(log_loss(y_true, y_prob, labels=labels))
    except Exception:
        return float("nan")


def safe_roc_auc(y_true, y_prob, labels, average="macro"):
    try:
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        labels = list(labels)
        if len(labels) < 2 or len(np.unique(y_true)) < 2:
            return float("nan")
        y_bin = label_binarize(y_true, classes=labels)
        if y_bin.ndim == 1:
            y_bin = y_bin.reshape(-1, 1)
        return float(roc_auc_score(y_bin, y_prob[:, labels], average=average, multi_class="ovr"))
    except Exception:
        return float("nan")


def safe_binary_auc(y_true_binary, y_score):
    try:
        y_true_binary = np.asarray(y_true_binary)
        if len(np.unique(y_true_binary)) < 2:
            return float("nan")
        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
        return float(auc(fpr, tpr))
    except Exception:
        return float("nan")


def compute_auc_table(y_true, y_prob, labels, class_names):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    labels = list(labels)
    class_names = list(class_names)
    rows = []
    for label in labels:
        if label >= y_prob.shape[1]:
            continue
        y_bin = (y_true == label).astype(int)
        class_auc = safe_binary_auc(y_bin, y_prob[:, label])
        rows.append({
            "Class ID": int(label),
            "Class Name": class_names[int(label)] if int(label) < len(class_names) else str(label),
            "AUC": class_auc,
            "ROC-AUC": class_auc,
            "Support": int((y_true == label).sum()),
        })

    macro_auc = safe_roc_auc(y_true, y_prob, labels, average="macro")
    micro_auc = safe_roc_auc(y_true, y_prob, labels, average="micro")
    weighted_auc = safe_roc_auc(y_true, y_prob, labels, average="weighted")
    rows.extend([
        {"Class ID": "macro", "Class Name": "Macro Average", "AUC": macro_auc, "ROC-AUC": macro_auc, "Support": int(len(y_true))},
        {"Class ID": "micro", "Class Name": "Micro Average", "AUC": micro_auc, "ROC-AUC": micro_auc, "Support": int(len(y_true))},
        {"Class ID": "weighted", "Class Name": "Weighted Average", "AUC": weighted_auc, "ROC-AUC": weighted_auc, "Support": int(len(y_true))},
    ])
    return pd.DataFrame(rows)


def safe_top_k(y_true, y_prob, labels, k):
    try:
        return float(top_k_accuracy_score(y_true, y_prob, k=k, labels=labels))
    except Exception:
        return float("nan")


def _slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text.strip())
    return re.sub(r"_+", "_", text).strip("_")


def _macro_specificity_from_labels(y_true, y_pred, labels) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = len(y_true)
    if total == 0:
        return float("nan")

    specs = []
    for label in labels:
        true_pos_mask = y_true == label
        pred_pos_mask = y_pred == label
        tp = int(np.logical_and(true_pos_mask, pred_pos_mask).sum())
        fp = int(np.logical_and(~true_pos_mask, pred_pos_mask).sum())
        fn = int(np.logical_and(true_pos_mask, ~pred_pos_mask).sum())
        tn = total - tp - fp - fn
        denom = tn + fp
        specs.append(tn / denom if denom > 0 else 0.0)
    return float(np.mean(specs))


def _macro_recall_from_labels(y_true, y_pred, labels) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = []
    for label in labels:
        mask = y_true == label
        support = int(mask.sum())
        if support == 0:
            continue
        tp = int(np.logical_and(mask, y_pred == label).sum())
        recalls.append(tp / support)
    return float(np.mean(recalls)) if recalls else float("nan")


def _outside_prediction_count(y_pred, allowed_labels) -> int:
    allowed = np.asarray(list(allowed_labels))
    y_pred = np.asarray(y_pred)
    return int((~np.isin(y_pred, allowed)).sum())


def _normalize_probability_rows(prob: np.ndarray) -> np.ndarray:
    """Normalisasi probabilitas per baris agar subset 3 class berjumlah 1."""
    prob = np.asarray(prob, dtype=np.float64)
    row_sum = prob.sum(axis=1, keepdims=True)
    return np.divide(prob, row_sum, out=np.zeros_like(prob, dtype=np.float64), where=row_sum != 0)


def _build_3class_evaluation_arrays(y_true, y_prob, class_names: Sequence[str]):
    report_class_names = [c for c in REPORT_CLASS_NAMES if c in class_names]
    if len(report_class_names) != 3:
        raise ValueError(
            "REPORT_CLASS_NAMES harus berisi tepat 3 class hama yang ada pada checkpoint/dataset. "
            f"Ditemukan: {report_class_names}. Class checkpoint: {list(class_names)}"
        )

    report_ids_original = [class_names.index(c) for c in report_class_names]
    pest_mask = np.isin(y_true, report_ids_original)
    y_true_pest_original = np.asarray(y_true)[pest_mask]
    y_prob_pest_original = np.asarray(y_prob)[pest_mask][:, report_ids_original]
    y_prob_3 = _normalize_probability_rows(y_prob_pest_original)

    original_to_report_id = {old_id: new_id for new_id, old_id in enumerate(report_ids_original)}
    y_true_3 = np.array([original_to_report_id[int(old_id)] for old_id in y_true_pest_original], dtype=int)
    y_pred_3 = y_prob_3.argmax(axis=1).astype(int) if y_prob_3.size else np.array([], dtype=int)
    labels_3 = list(range(len(report_class_names)))

    return report_class_names, labels_3, y_true_3, y_pred_3, y_prob_3, pest_mask


def evaluate_one(checkpoint: Path, args, output_dir: Path):
    device = get_device()
    model, model_name, class_names, meta = load_model_from_checkpoint(checkpoint, args.model_name, CLASS_NAMES, device)

    test_ds = FixedClassImageFolder(
        Path(args.dataset_dir) / "test",
        class_names=class_names,
        transform=build_transforms("test", IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD),
    )
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    y_true, _y_pred_original, y_prob, total_time, total_images_all = collect_predictions(model, loader, device)

    safe_name = _slug(checkpoint.stem)
    model_out = output_dir / safe_name
    model_out.mkdir(parents=True, exist_ok=True)

    info = checkpoint_info(checkpoint, model_name)
    save_json(info, model_out / "checkpoint_info.json")

    report_class_names, labels_3, y_true_3, y_pred_3, y_prob_3, pest_mask = _build_3class_evaluation_arrays(
        y_true,
        y_prob,
        class_names,
    )
    total_images_3 = int(len(y_true_3))

    report_3 = classification_report(
        y_true_3,
        y_pred_3,
        labels=labels_3,
        target_names=report_class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_3).transpose().to_csv(model_out / "classification_report_3class.csv")
    pd.DataFrame(report_3).transpose().to_csv(model_out / "classification_report_main_3class.csv")

    cm_3 = confusion_matrix(y_true_3, y_pred_3, labels=labels_3)
    save_confusion_matrix_outputs(
        cm_3,
        row_labels=report_class_names,
        col_labels=report_class_names,
        title_prefix=f"3-Class Pest Confusion Matrix - {safe_name}",
        base_path=model_out / "confusion_matrix_3class",
    )
    
    save_confusion_matrix_outputs(
        cm_3,
        row_labels=report_class_names,
        col_labels=report_class_names,
        title_prefix=f"3-Class Pest Confusion Matrix - {safe_name}",
        base_path=model_out / "confusion_matrix_main_3class",
    )

    # ---------------------- ROC / AUC: 3 kelas hama saja ----------------------
    auc_3_df = compute_auc_table(y_true_3, y_prob_3, labels_3, report_class_names)
    auc_3_df.to_csv(model_out / "roc_auc_3class.csv", index=False)
    auc_3_df.to_csv(model_out / "roc_auc_main_3class.csv", index=False)
    if not getattr(args, "skip_roc_plots", False):
        plot_roc_curve_blue(
            y_true_3,
            y_prob_3,
            labels_3,
            report_class_names,
            f"ROC Curve / AUC 3 Pest Classes - {safe_name}",
            model_out / "roc_curve_3class.png",
        )
        # Nama lama tetap dibuat sebagai alias agar file laporan lama tidak perlu banyak diubah.
        plot_roc_curve_blue(
            y_true_3,
            y_prob_3,
            labels_3,
            report_class_names,
            f"ROC Curve / AUC 3 Pest Classes - {safe_name}",
            model_out / "roc_curve_main_3class.png",
        )

    # ---------------------- Metrics: hanya 3 class ----------------------
    common_meta = {
        "Model": safe_name,
        "Checkpoint Path": str(checkpoint),
        "Checkpoint Type": info.get("checkpoint_kind", "unknown"),
        "Stage": info.get("stage", meta.get("stage", "unknown")),
        "Version": meta.get("version", info.get("version", "unknown")),
        "Architecture": model_name,
        "Best Val F1": meta.get("best_val_f1", info.get("best_val_f1", float("nan"))),
        "Test Images": total_images_3,
        "Total Test Images Before 3-Class Filter": int(total_images_all),
        "Ignored Non-Pest Test Images": int(total_images_all - total_images_3),
        "Latency per Image (ms)": (total_time / max(1, total_images_all)) * 1000,
        "Throughput FPS": total_images_all / max(total_time, 1e-9),
        "Model Size (MB)": checkpoint.stat().st_size / (1024 * 1024),
    }

    metrics_3 = {
        **common_meta,
        "Report Scope": "main_3_pest_classes",
        "Classes Evaluated": "|".join(report_class_names),
        "Accuracy": accuracy_score(y_true_3, y_pred_3) if total_images_3 else float("nan"),
        "Precision Macro": precision_score(y_true_3, y_pred_3, labels=labels_3, average="macro", zero_division=0),
        "Recall Macro": recall_score(y_true_3, y_pred_3, labels=labels_3, average="macro", zero_division=0),
        "F1 Macro": f1_score(y_true_3, y_pred_3, labels=labels_3, average="macro", zero_division=0),
        "Balanced Accuracy": _macro_recall_from_labels(y_true_3, y_pred_3, labels_3),
        "Specificity Macro": _macro_specificity_from_labels(y_true_3, y_pred_3, labels_3),
        "Cohen Kappa": cohen_kappa_score(y_true_3, y_pred_3),
        "MCC": matthews_corrcoef(y_true_3, y_pred_3),
        "Log Loss": safe_log_loss(y_true_3, y_prob_3, labels_3),
        "ROC-AUC Macro": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="macro"),
        "ROC-AUC Micro": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="micro"),
        "ROC-AUC Weighted": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="weighted"),
        "AUC Macro": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="macro"),
        "AUC Micro": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="micro"),
        "AUC Weighted": safe_roc_auc(y_true_3, y_prob_3, labels_3, average="weighted"),
        "Top-3 Accuracy": safe_top_k(y_true_3, y_prob_3, labels_3, k=min(3, len(labels_3))),
    }

    # Simpan prediksi mentah versi laporan. File ini hanya memuat tiga class hama.
    confidence = y_prob_3.max(axis=1) if y_prob_3.size else []
    pred_df = pd.DataFrame({
        "y_true_id": y_true_3,
        "y_true_name": [report_class_names[int(i)] for i in y_true_3],
        "y_pred_id": y_pred_3,
        "y_pred_name": [report_class_names[int(i)] for i in y_pred_3],
        "confidence": confidence,
        "is_correct": y_true_3 == y_pred_3,
    })
    for idx, cls in enumerate(report_class_names):
        pred_df[f"prob_{cls}"] = y_prob_3[:, idx]
    pred_df.to_csv(model_out / "raw_predictions.csv", index=False)
    pred_df.to_csv(model_out / "raw_predictions_3class.csv", index=False)

    return metrics_3, info


def _evaluation_jobs(args):
    """Susun pekerjaan evaluasi berdasarkan versi training.

    Default baru: --eval-version both sehingga v1_standard dan v2_optimized
    dievaluasi dalam satu kali running. Jika --checkpoint diisi manual,
    script hanya mengevaluasi checkpoint manual tersebut.
    """
    if args.checkpoint:
        manual_summary = _resolve_user_path(args.training_summary) if args.training_summary else OUTPUT_ROOT / "v2_optimized" / "training_summary.csv"
        manual_output = _resolve_user_path(args.output_dir) if args.output_dir else OUTPUT_ROOT / "evaluation_manual"
        return [{
            "version_label": "manual",
            "summary": manual_summary,
            "search_root": manual_summary.parent,
            "output_dir": manual_output,
        }]

    presets = {
        "v1": {
            "version_label": "v1_standard",
            "summary": OUTPUT_ROOT / "v1_standard" / "training_summary.csv",
            "search_root": OUTPUT_ROOT / "v1_standard",
            "output_dir": OUTPUT_ROOT / "evaluation_v1_best",
        },
        "v2": {
            "version_label": "v2_optimized",
            "summary": OUTPUT_ROOT / "v2_optimized" / "training_summary.csv",
            "search_root": OUTPUT_ROOT / "v2_optimized",
            "output_dir": OUTPUT_ROOT / "evaluation_v2_best",
        },
    }

    keys = ["v1", "v2"] if args.eval_version == "both" else [args.eval_version]
    jobs = []
    for key in keys:
        job = dict(presets[key])
        # --training-summary hanya override saat evaluasi satu versi, agar mode both tetap jelas v1 dan v2.
        if args.training_summary and args.eval_version != "both":
            job["summary"] = _resolve_user_path(args.training_summary)
            job["search_root"] = job["summary"].parent
        if args.output_dir:
            base_out = _resolve_user_path(args.output_dir)
            job["output_dir"] = base_out if len(keys) == 1 else base_out / job["version_label"]
        jobs.append(job)
    return jobs


def _run_evaluation_job(args, job: Dict[str, Path]) -> pd.DataFrame:
    training_summary = Path(job["summary"])
    search_root = Path(job["search_root"])
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    args.training_summary = str(_resolve_user_path(training_summary))
    args.output_dir = str(_resolve_user_path(output_dir))

    print("\n" + "=" * 70)
    print(f"EVALUASI {job['version_label']}")
    print("=" * 70)
    print(f"PROJECT_ROOT     = {PROJECT_ROOT}")
    print(f"OUTPUT_ROOT      = {OUTPUT_ROOT}")
    print(f"search_root      = {search_root}")
    print(f"training_summary = {training_summary}")
    print(f"output_dir       = {output_dir}")

    if args.checkpoint:
        checkpoints = [_resolve_user_path(p) for p in args.checkpoint]
        selection_label = "manual"
    else:
        checkpoints = discover_checkpoints(args.selection, training_summary, search_root=search_root)
        selection_label = args.selection

    checkpoints = [p for p in checkpoints if p.is_file()]
    if not checkpoints:
        searched = [
            f"PROJECT_ROOT={PROJECT_ROOT}",
            f"OUTPUT_ROOT={OUTPUT_ROOT}",
            f"search_root={search_root}",
            f"training_summary={training_summary}",
        ]
        raise FileNotFoundError(
            "Checkpoint .pth tidak ditemukan. Script sudah mencari di:\n- "
            + "\n- ".join(searched)
            + "\n\nSolusi cepat:\n"
            "1) Pastikan folder v1_standard/v2_optimized berisi file .pth, atau\n"
            "2) Jalankan: python src/evaluate_models.py --eval-version both --selection best, atau\n"
            "3) Evaluasi manual, contoh:\n"
            "   python src/evaluate_models.py --checkpoint cnn_results/v1_standard/v1_standard_best_mobilenetv3_small_fine.pth"
        )

    selected_rows = [checkpoint_info(p, args.model_name) for p in checkpoints]
    for row in selected_rows:
        row["Evaluation Version"] = job["version_label"]
    pd.DataFrame(selected_rows).to_csv(output_dir / "selected_checkpoints.csv", index=False)
    save_json({"version": job["version_label"], "selection": selection_label, "checkpoints": selected_rows}, output_dir / "selected_checkpoints.json")

    if not args.skip_training_history_plots:
        history_manifest = save_training_history_outputs(training_summary, output_dir)
        if not history_manifest.empty:
            print("Training history plots saved to:", output_dir / "training_history")

    print("Selected checkpoints for evaluation:")
    for p in checkpoints:
        print("  -", p)

    all_metrics = []
    for ckpt in checkpoints:
        print("Evaluating:", ckpt)
        metrics_3, _ = evaluate_one(ckpt, args, output_dir)
        metrics_3["Evaluation Version"] = job["version_label"]
        all_metrics.append(metrics_3)

    df = pd.DataFrame(all_metrics)
    suffix = "best" if selection_label == "best" else "manual" if selection_label == "manual" else "all"
    df.to_csv(output_dir / "overall_evaluation_results.csv", index=False)
    df.to_csv(output_dir / f"overall_evaluation_results_{suffix}.csv", index=False)
    df.to_csv(output_dir / "overall_evaluation_results_3class_only.csv", index=False)
    df.to_csv(output_dir / f"overall_evaluation_results_{suffix}_3class_only.csv", index=False)

    console_cols = [
        c for c in [
            "Evaluation Version",
            "Architecture",
            "Report Scope",
            "Accuracy",
            "F1 Macro",
            "ROC-AUC Macro",
            "AUC Macro",
            "Balanced Accuracy",
            "Latency per Image (ms)",
            "Throughput FPS",
            "Model Size (MB)",
            "Checkpoint Path",
        ]
        if c in df.columns
    ]
    with pd.option_context("display.max_columns", None, "display.width", 240, "display.max_colwidth", 90):
        print(df[console_cols])
    print("Saved to:", output_dir)
    return df

def main():
    args = parse_args()

    # Paksa semua path mengikuti root project saat ini.
    args.dataset_dir = str(_resolve_user_path(args.dataset_dir))

    set_seed(args.seed, deterministic=False)
    print_cuda_diagnostics()

    jobs = _evaluation_jobs(args)
    result_frames = []
    for job in jobs:
        result_frames.append(_run_evaluation_job(args, job))

    if len(result_frames) > 1:
        combined_dir = OUTPUT_ROOT / "evaluation_compare_v1_v2"
        combined_dir.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(result_frames, ignore_index=True)
        combined.to_csv(combined_dir / "overall_evaluation_results_v1_v2_combined.csv", index=False)
        combined.to_csv(combined_dir / "overall_evaluation_results_v1_v2_combined_3class_only.csv", index=False)
        print("\nCombined V1 + V2 summary saved to:", combined_dir)



if __name__ == "__main__":
    main()
