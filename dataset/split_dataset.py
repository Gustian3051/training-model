"""Split 70/15/15 berbasis GRUP near-duplicate + normalisasi seluruh citra ke JPEG.

Foto yang hampir identik (dHash, termasuk versi cermin) dikelompokkan, dan satu grup
tidak pernah terpecah ke train/val/test. Ini mencegah kebocoran data yang tidak
tertangkap oleh audit SHA-256.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

# Memungkinkan script dipanggil langsung dari subfolder dataset/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import imghash

SPLITS = ("train", "val", "test")


def validate_ratios() -> None:
    if abs(config.TRAIN_RATIO + config.VAL_RATIO + config.TEST_RATIO - 1.0) > 1e-9:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO harus = 1.0")


def get_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)


def calculate_split_counts(total: int) -> tuple[int, int, int]:
    train_count = round(total * config.TRAIN_RATIO)
    val_count = round(total * config.VAL_RATIO)
    return train_count, val_count, total - train_count - val_count


def assign_groups(groups: list[list[Path]], counts: tuple[int, int, int],
                  rng: random.Random) -> dict[str, list[Path]]:
    """Tempatkan grup utuh ke split dengan sisa kuota terbesar (grup besar lebih dulu)."""
    targets = dict(zip(SPLITS, counts))
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=len, reverse=True)  # stabil: urutan acak dipertahankan untuk ukuran sama
    assigned: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for group in order:
        split = max(SPLITS, key=lambda s: targets[s] - len(assigned[s]))
        assigned[split].extend(group)
    return assigned


def convert_to_jpeg(source: Path, target: Path) -> None:
    """Konversi encoding sebenarnya ke JPEG RGB (bukan sekadar ganti ekstensi)."""
    try:
        with Image.open(source) as image:
            if getattr(image, "is_animated", False):
                image.seek(0)  # GIF: frame pertama
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "P"):
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
                image_rgb = background
            else:
                image_rgb = image.convert("RGB")
            target.parent.mkdir(parents=True, exist_ok=True)
            image_rgb.save(target, format="JPEG", quality=95, optimize=True, subsampling=0)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RuntimeError(f"Gagal membaca/mengonversi citra:\nSource : {source}\nError  : {exc}") from exc


def copy_files(files: list[Path], destination: Path, class_code: str) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    targets = []
    for index, source in enumerate(files, start=1):
        target = destination / f"{class_code}_{index:04d}.jpg"
        convert_to_jpeg(source, target)
        targets.append(target)
    return targets


def prepare_output(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split in SPLITS:
        for code in config.CLASS_MAP:
            (output_dir / split / code).mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split 70/15/15 berbasis grup near-duplicate untuk 4 kelas + normalisasi JPEG.")
    parser.add_argument("--source", type=Path, default=config.CLEAN_RAW_DIR)
    parser.add_argument("--output", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--hash-size", type=int, default=config.NEAR_DUP_HASH_SIZE)
    parser.add_argument("--max-hamming", type=int, default=config.NEAR_DUP_MAX_DISTANCE,
                        help="Jarak Hamming maksimum dHash agar dua foto dianggap near-duplicate")
    parser.add_argument("--allow-cross-class-near-dup", action="store_true",
                        help="Hanya beri peringatan (bukan gagal) bila near-duplicate lintas kelas")
    args = parser.parse_args()

    source_dir, output_dir = args.source.resolve(), args.output.resolve()
    validate_ratios()
    if not source_dir.exists():
        raise FileNotFoundError(
            f"Sumber dataset tidak ditemukan: {source_dir}\n"
            "Jalankan clean_raw_dataset.py terlebih dahulu atau gunakan --source raw")

    print("=" * 78)
    print("SPLIT DATASET 70 / 15 / 15 BERBASIS GRUP NEAR-DUPLICATE - 4 KELAS")
    print("=" * 78)
    print(f"Source : {source_dir}\nOutput : {output_dir}")
    print(f"dHash {args.hash_size}x{args.hash_size}, jarak Hamming <= {args.max_hamming}\n")

    # ---- Kumpulkan & hash SEBELUM menghapus output lama (gagal = dataset lama utuh) ----
    paths: list[Path] = []
    codes: list[str] = []
    for code in config.CLASS_MAP:
        class_dir = source_dir / code
        if not class_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")
        images = get_images(class_dir)
        if not images:
            raise RuntimeError(f"Tidak ada citra valid pada {class_dir}")
        paths.extend(images)
        codes.extend([code] * len(images))

    print("Menghitung hash near-duplicate...")
    hashes = imghash.hash_images(paths, args.hash_size)
    group_distance = args.max_hamming + config.NEAR_DUP_SPLIT_MARGIN
    print(f"Ambang pengelompokan = {args.max_hamming} + margin {config.NEAR_DUP_SPLIT_MARGIN} = {group_distance}")
    pairs = imghash.near_duplicate_pairs(hashes, group_distance)
    cross = [(i, j, d) for i, j, d in pairs if codes[i] != codes[j]]
    same = [(i, j, d) for i, j, d in pairs if codes[i] == codes[j]]
    print(f"Pasangan near-duplicate: {len(same)} satu kelas, {len(cross)} lintas kelas")

    if cross:
        print("\nNEAR-DUPLICATE LINTAS KELAS (kemungkinan konflik label):")
        for i, j, d in cross[:20]:
            print(f"  d={d:3d} | {codes[i]}:{paths[i].name}  <->  {codes[j]}:{paths[j].name}")
        if not args.allow_cross_class_near_dup:
            raise SystemExit(
                f"\n{len(cross)} pasangan near-duplicate lintas kelas. Periksa manual dan hapus/relabel "
                "dari data/raw, atau jalankan ulang dengan --allow-cross-class-near-dup "
                "(atau turunkan --max-hamming bila terlalu sensitif).")

    # Grup hanya dibentuk dari pasangan satu kelas.
    labels = imghash.group_labels(len(paths), same)
    index_of = {p: i for i, p in enumerate(paths)}

    prepare_output(output_dir)
    summary_rows: list[dict] = []
    manifest: list[dict] = []

    for code, internal_name in config.CLASS_MAP.items():
        members = [i for i, c in enumerate(codes) if c == code]
        groups: dict[int, list[Path]] = defaultdict(list)
        for i in members:
            groups[labels[i]].append(paths[i])
        group_list = list(groups.values())

        counts = calculate_split_counts(len(members))
        assigned = assign_groups(group_list, counts, random.Random(config.SEED + int(code)))
        empty = [s for s in SPLITS if not assigned[s]]
        if empty:
            raise RuntimeError(
                f"Kelas {code}: split kosong {empty}. Hanya {len(group_list)} grup unik dari "
                f"{len(members)} citra; tambah data yang benar-benar berbeda.")

        row = {"class_code": code, "class_name": config.DISPLAY_NAMES[internal_name],
               "total_original": len(members), "unique_groups": len(group_list),
               "largest_group": max(len(g) for g in group_list)}
        for split in SPLITS:
            files = sorted(assigned[split])
            targets = copy_files(files, output_dir / split / code, code)
            for src, dst in zip(files, targets):
                manifest.append({"class_code": code, "split": split, "source": str(src),
                                 "output": str(dst.relative_to(output_dir)),
                                 "group_id": labels[index_of[src]],
                                 "group_size": len(groups[labels[index_of[src]]])})
            row[f"{split}_original"] = len(files)
            row[f"{split}_jpeg"] = len(targets)
        summary_rows.append(row)

        share = {s: row[f"{s}_original"] / len(members) for s in SPLITS}
        print(f"{code} - {row['class_name']:<22} | total={len(members):4d} grup={len(group_list):4d} "
              f"train={row['train_original']:4d} val={row['val_original']:4d} test={row['test_original']:4d}")
        if abs(share["val"] - config.VAL_RATIO) > .05 or abs(share["test"] - config.TEST_RATIO) > .05:
            print(f"   [PERINGATAN] proporsi menyimpang akibat grup besar (terbesar={row['largest_group']}): "
                  f"train/val/test = {share['train']:.2f}/{share['val']:.2f}/{share['test']:.2f}")

    write_csv(output_dir / "split_summary.csv", summary_rows)
    write_csv(output_dir / "split_manifest.csv", manifest)
    write_csv(output_dir / "near_duplicate_pairs.csv",
              [{"distance": d, "class_a": codes[i], "file_a": str(paths[i]),
                "class_b": codes[j], "file_b": str(paths[j])} for i, j, d in pairs],
              ["distance", "class_a", "file_a", "class_b", "file_b"])
    (output_dir / "split_summary.json").write_text(json.dumps({
        "seed": config.SEED,
        "method": "group split by near-duplicate (dHash incl. mirror)",
        "near_duplicate": {"hash_size": args.hash_size, "max_hamming": args.max_hamming,
                           "grouping_distance": group_distance,
                           "pairs_same_class": len(same), "pairs_cross_class": len(cross)},
        "ratios": {"train": config.TRAIN_RATIO, "val": config.VAL_RATIO, "test": config.TEST_RATIO},
        "image_normalization": {"output_format": "JPEG", "extension": ".jpg", "color_mode": "RGB",
                               "jpeg_quality": 95},
        "classes": summary_rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print("SPLIT SELESAI")
    print("=" * 78)
    train_counts = {r["class_code"]: r["train_jpeg"] for r in summary_rows}
    print(f"Jumlah train per kelas: {train_counts}")
    if len(set(train_counts.values())) != 1:
        print("Train tidak seimbang: training memakai class weight (config.IMBALANCE_MODE) "
              "alih-alih menggandakan citra. augment_negative_train.py bersifat opsional.")
    print("Selanjutnya: python dataset/audit_dataset.py")


if __name__ == "__main__":
    main()
