from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from configs.config import OUTPUT_ROOT


# =========================================================
# Benchmark arsitektur setelah evaluasi checkpoint terbaik
# =========================================================
# Script ini membaca hasil evaluate_models.py. Default-nya menggunakan file:
# cnn_results/evaluation/overall_evaluation_results_best_3class_only.csv
# sehingga benchmark yang muncul berasal dari .pth terbaik setiap arsitektur.
# =========================================================


def parse_args():
    parser = argparse.ArgumentParser(description="Membuat tabel dan grafik benchmark arsitektur CNN dari checkpoint terbaik.")
    parser.add_argument(
        "--eval-csv",
        default=str(OUTPUT_ROOT / "evaluation" / "overall_evaluation_results_best_3class_only.csv"),
        help="CSV hasil evaluasi. Default: hasil evaluasi best checkpoint 3 class.",
    )
    parser.add_argument("--output-dir", default=str(OUTPUT_ROOT / "benchmark_architectures"))
    parser.add_argument(
        "--dedupe-best-per-architecture",
        action="store_true",
        default=True,
        help="Jika ada duplikat arsitektur, ambil F1 tertinggi per arsitektur.",
    )
    return parser.parse_args()


def _safe_read_eval_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path)

    fallback = OUTPUT_ROOT / "evaluation" / "overall_evaluation_results_3class_only.csv"
    if fallback.is_file():
        print(f"WARNING: {path} tidak ditemukan. Memakai fallback: {fallback}")
        return pd.read_csv(fallback)

    raise FileNotFoundError(
        f"File evaluasi tidak ditemukan: {path}\n"
        "Jalankan evaluasi dulu:\n"
        "python src/evaluate_models.py"
    )


def _metric_columns(df: pd.DataFrame):
    wanted = [
        "Accuracy",
        "Precision Macro",
        "Recall Macro",
        "F1 Macro",
        "ROC-AUC Macro",
        "ROC-AUC Micro",
        "AUC Macro",
        "AUC Micro",
        "Balanced Accuracy",
        "Specificity Macro",
        "Cohen Kappa",
        "MCC",
        "Latency per Image (ms)",
        "Throughput FPS",
        "Model Size (MB)",
        "Best Val F1",
        "Test Images",
        "Predicted Outside 3-Class Count",
        "Predicted Outside 3-Class (%)",
    ]
    return [c for c in wanted if c in df.columns]


def _plot_bar(df: pd.DataFrame, metric: str, out: Path):
    if metric not in df.columns or df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = df["Architecture"].astype(str)
    if "Stage" in df.columns:
        labels = labels + "\n" + df["Stage"].astype(str)
    ax.bar(labels, df[metric].values)
    ax.set_title(f"Benchmark {metric} - Checkpoint Terbaik per Arsitektur")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", labelrotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    filename = f"benchmark_{metric.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')}.png"
    fig.savefig(out / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    eval_path = Path(args.eval_csv)
    df = _safe_read_eval_csv(eval_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if "Report Scope" in df.columns:
        df = df[df["Report Scope"] == "main_3_pest_classes"].copy()

    if args.dedupe_best_per_architecture and "Architecture" in df.columns and "F1 Macro" in df.columns:
        # Jika user mengevaluasi mode all/manual dan ada beberapa checkpoint satu arsitektur,
        # benchmark tetap mengambil yang paling baik berdasarkan F1 test.
        df = df.sort_values(by=["F1 Macro", "Accuracy"], ascending=False, na_position="last")
        df = df.drop_duplicates(subset=["Architecture"], keep="first")

    metric_cols = _metric_columns(df)
    base_cols = [c for c in ["Model", "Checkpoint Path", "Checkpoint Type", "Stage", "Version", "Architecture", "Report Scope"] if c in df.columns]
    summary = df[[*base_cols, *metric_cols]].copy()

    sort_cols = [c for c in ["F1 Macro", "Accuracy", "Throughput FPS"] if c in summary.columns]
    if sort_cols:
        summary = summary.sort_values(by=sort_cols, ascending=[False] * len(sort_cols), na_position="last")

    summary.to_csv(out / "benchmark_architectures_summary.csv", index=False)

    if not summary.empty:
        best_by_f1 = summary.iloc[0]
        pd.DataFrame([best_by_f1]).to_csv(out / "best_model_by_f1.csv", index=False)

        # Rekomendasi deployment mobile: F1 tinggi, latency rendah, size kecil.
        deploy = summary.copy()
        if {"F1 Macro", "Latency per Image (ms)", "Model Size (MB)"}.issubset(deploy.columns):
            deploy["Deployment Score"] = (
                deploy["F1 Macro"].rank(ascending=True, pct=True) * 0.60
                + deploy["Latency per Image (ms)"].rank(ascending=False, pct=True) * 0.25
                + deploy["Model Size (MB)"].rank(ascending=False, pct=True) * 0.15
            )
            deploy = deploy.sort_values("Deployment Score", ascending=False)
            deploy.to_csv(out / "best_model_for_mobile_deployment.csv", index=False)

    for metric in ["Accuracy", "F1 Macro", "ROC-AUC Macro", "AUC Macro", "Precision Macro", "Recall Macro", "Latency per Image (ms)", "Throughput FPS", "Model Size (MB)"]:
        _plot_bar(summary, metric, out)

    print(summary)
    print("Benchmark saved to:", out)


if __name__ == "__main__":
    main()
