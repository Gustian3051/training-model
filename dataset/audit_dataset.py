from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image

import sys
# Memungkinkan script dipanggil langsung dari subfolder dataset/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import imghash


def collect_split_files(dataset_dir: Path, split: str) -> tuple[list[Path], list[str]]:
    split_dir = dataset_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Folder split tidak ditemukan: {split_dir}")

    paths: list[Path] = []
    codes: list[str] = []

    for code in config.CLASS_MAP:
        class_dir = split_dir / code
        if not class_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")

        class_files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS
        )
        if not class_files:
            raise RuntimeError(f"Tidak ada citra valid pada {class_dir}")

        paths.extend(class_files)
        codes.extend([code] * len(class_files))

    return paths, codes


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--hash-size", type=int, default=config.NEAR_DUP_HASH_SIZE)
    parser.add_argument("--max-hamming", type=int, default=config.NEAR_DUP_MAX_DISTANCE)
    args = parser.parse_args()

    dataset_dir = args.dataset.resolve()

    print("=" * 78)
    print("AUDIT DATASET - 4 KELAS")
    print("=" * 78)
    print("Dataset:", dataset_dir)

    total = 0
    hashes = defaultdict(list)
    errors: list[str] = []
    bad_augmented_locations: list[str] = []
    counts_by_split: dict[str, dict[str, int]] = {}
    entries: list[tuple[str, str, Path]] = []

    for split in ["train", "val", "test"]:
        paths, codes = collect_split_files(dataset_dir, split)
        class_counts = {code: 0 for code in config.CLASS_MAP}

        for path, code in zip(paths, codes):
            class_counts[code] += 1
            total += 1

            if path.name.lower().startswith("aug_"):
                if split != "train" or code != config.NEGATIVE_CLASS_CODE:
                    bad_augmented_locations.append(str(path))

            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                errors.append(f"CORRUPT: {path} | {exc}")
                continue

            hashes[hash_file(path)].append((split, code, str(path)))
            entries.append((split, code, path))

        counts_by_split[split] = class_counts
        print(f"\n[{split.upper()}]")
        for code, count in class_counts.items():
            name = config.DISPLAY_NAMES[config.CLASS_MAP[code]]
            print(f"{code} - {name:24s}: {count}")

    leakage = []
    cross_label_duplicates = []

    for digest, occurrences in hashes.items():
        if len(occurrences) < 2:
            continue

        split_set = {item[0] for item in occurrences}
        class_set = {item[1] for item in occurrences}

        if len(split_set) > 1:
            leakage.append((digest, occurrences))
        if len(class_set) > 1:
            cross_label_duplicates.append((digest, occurrences))

    # Near-duplicate (dHash, termasuk cermin) lintas split / lintas label.
    print("\nMenghitung hash near-duplicate...")
    near_hashes = imghash.hash_images([e[2] for e in entries], args.hash_size)
    near_pairs = imghash.near_duplicate_pairs(near_hashes, args.max_hamming)
    near_leakage = [(i, j, d) for i, j, d in near_pairs if entries[i][0] != entries[j][0]]
    near_cross_label = [(i, j, d) for i, j, d in near_pairs if entries[i][1] != entries[j][1]]

    print("\n" + "=" * 78)
    print("HASIL AUDIT")
    print("=" * 78)
    print("Total citra                  :", total)
    print("Citra corrupt                :", len(errors))
    print("Exact duplicate lintas split :", len(leakage))
    print("Exact duplicate lintas label :", len(cross_label_duplicates))
    print("Augmentasi salah lokasi      :", len(bad_augmented_locations))
    print("Near-duplicate lintas split  :", len(near_leakage))
    print("Near-duplicate lintas label  :", len(near_cross_label))

    for title, found in (("NEAR-DUPLICATE LINTAS SPLIT", near_leakage),
                         ("NEAR-DUPLICATE LINTAS LABEL", near_cross_label)):
        if found:
            print(f"\n{title}:")
            for i, j, d in found[:20]:
                print(f"  d={d:3d} | {entries[i][0]}/{entries[i][1]}/{entries[i][2].name}"
                      f"  <->  {entries[j][0]}/{entries[j][1]}/{entries[j][2].name}")

    if errors:
        print("\nCITRA CORRUPT:")
        for item in errors[:50]:
            print("-", item)

    if leakage:
        print("\nDUPLIKAT LINTAS SPLIT:")
        for digest, items in leakage[:20]:
            print("SHA256:", digest)
            for item in items:
                print("  ", item)

    if cross_label_duplicates:
        print("\nDUPLIKAT LINTAS LABEL:")
        for digest, items in cross_label_duplicates[:20]:
            print("SHA256:", digest)
            for item in items:
                print("  ", item)

    if bad_augmented_locations:
        print("\nFILE AUGMENTASI DI LOKASI YANG TIDAK BOLEH:")
        for item in bad_augmented_locations[:50]:
            print("-", item)

    train_counts = counts_by_split["train"]
    if len(set(train_counts.values())) != 1:
        print("\n[WARNING] Jumlah train belum seimbang:", train_counts)
        print("Training menangani ini lewat class weight (config.IMBALANCE_MODE); bukan kegagalan audit.")

    if errors or leakage or cross_label_duplicates or bad_augmented_locations or near_leakage or near_cross_label:
        raise SystemExit("\nAUDIT GAGAL. Perbaiki dataset sebelum training.")

    print("\nAUDIT PASS. Dataset siap digunakan untuk training.")


if __name__ == "__main__":
    main()
