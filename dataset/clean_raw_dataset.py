from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

from PIL import Image, ImageOps

import sys
# Memungkinkan script dipanggil langsung dari subfolder dataset/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image(path: Path) -> tuple[bool, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        # Buka sekali lagi agar decoder benar-benar membaca pixel.
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").load()
        return True, None
    except Exception as exc:
        return False, str(exc)


def get_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )


def reset_output(clean_dir: Path, rejected_dir: Path) -> None:
    for path in (clean_dir, rejected_dir):
        if path.exists():
            shutil.rmtree(path)

    for code in config.CLASS_MAP:
        (clean_dir / code).mkdir(parents=True, exist_ok=True)
        (rejected_dir / "duplicate_within_class" / code).mkdir(
            parents=True, exist_ok=True
        )
        (rejected_dir / "duplicate_cross_class" / code).mkdir(
            parents=True, exist_ok=True
        )
        (rejected_dir / "corrupt" / code).mkdir(parents=True, exist_ok=True)


def copy_rejected(source: Path, destination_dir: Path) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    counter = 1
    while destination.exists():
        destination = destination_dir / f"{source.stem}_{counter}{source.suffix.lower()}"
        counter += 1
    shutil.copy2(source, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validasi raw/01..04 tanpa mengubah dataset asli."
    )
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR)
    parser.add_argument("--clean", type=Path, default=config.CLEAN_RAW_DIR)
    parser.add_argument("--rejected", type=Path, default=config.REJECTED_RAW_DIR)
    args = parser.parse_args()

    raw_dir = args.raw.resolve()
    clean_dir = args.clean.resolve()
    rejected_dir = args.rejected.resolve()

    if not raw_dir.exists():
        raise FileNotFoundError(f"Folder raw tidak ditemukan: {raw_dir}")

    missing = [code for code in config.CLASS_MAP if not (raw_dir / code).exists()]
    if missing:
        raise FileNotFoundError(
            "Folder kelas raw belum lengkap: " + ", ".join(missing)
        )

    reset_output(clean_dir, rejected_dir)

    global_hashes: dict[str, tuple[str, Path]] = {}
    summary_rows: list[dict] = []
    issue_rows: list[dict] = []
    cross_class_conflicts = 0

    print("=" * 78)
    print("CLEAN RAW DATASET - 4 KELAS")
    print("Raw tetap utuh; hasil bersih disimpan ke raw_clean.")
    print("=" * 78)

    for code, internal_name in config.CLASS_MAP.items():
        class_dir = raw_dir / code
        files = get_images(class_dir)
        unique: list[Path] = []
        duplicates_same = 0
        duplicates_cross = 0
        corrupt = 0
        seen_in_class: dict[str, Path] = {}

        print(f"\n[{code}] {config.DISPLAY_NAMES[internal_name]}")
        print(f"Raw images: {len(files)}")

        for source in files:
            valid, error = validate_image(source)
            if not valid:
                corrupt += 1
                dst = copy_rejected(source, rejected_dir / "corrupt" / code)
                issue_rows.append(
                    {
                        "type": "corrupt",
                        "class_code": code,
                        "source": str(source),
                        "reference": "",
                        "saved_to": str(dst),
                        "detail": error or "",
                    }
                )
                continue

            digest = sha256_file(source)

            if digest in seen_in_class:
                duplicates_same += 1
                reference = seen_in_class[digest]
                dst = copy_rejected(
                    source, rejected_dir / "duplicate_within_class" / code
                )
                issue_rows.append(
                    {
                        "type": "duplicate_within_class",
                        "class_code": code,
                        "source": str(source),
                        "reference": str(reference),
                        "saved_to": str(dst),
                        "detail": digest,
                    }
                )
                continue

            if digest in global_hashes:
                previous_code, reference = global_hashes[digest]
                if previous_code != code:
                    duplicates_cross += 1
                    cross_class_conflicts += 1
                    dst = copy_rejected(
                        source, rejected_dir / "duplicate_cross_class" / code
                    )
                    issue_rows.append(
                        {
                            "type": "duplicate_cross_class",
                            "class_code": code,
                            "source": str(source),
                            "reference": str(reference),
                            "saved_to": str(dst),
                            "detail": f"SHA256={digest}; previous_class={previous_code}",
                        }
                    )
                    continue

            seen_in_class[digest] = source
            global_hashes[digest] = (code, source)
            unique.append(source)

        for index, source in enumerate(unique, start=1):
            extension = source.suffix.lower()
            destination = clean_dir / code / f"{code}_{index:04d}{extension}"
            shutil.copy2(source, destination)

        summary_rows.append(
            {
                "class_code": code,
                "class_name": config.DISPLAY_NAMES[internal_name],
                "raw": len(files),
                "unique": len(unique),
                "duplicate_within_class": duplicates_same,
                "duplicate_cross_class": duplicates_cross,
                "corrupt": corrupt,
            }
        )

        print(f"Unique       : {len(unique)}")
        print(f"Duplicate    : {duplicates_same}")
        print(f"Label conflict: {duplicates_cross}")
        print(f"Corrupt      : {corrupt}")

    with (clean_dir / "clean_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    issue_fields = ["type", "class_code", "source", "reference", "saved_to", "detail"]
    with (rejected_dir / "issues.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=issue_fields)
        writer.writeheader()
        writer.writerows(issue_rows)

    print("\n" + "=" * 78)
    print("CLEANING SELESAI")
    print("=" * 78)
    print("Raw asli       :", raw_dir)
    print("Dataset bersih :", clean_dir)
    print("Rejected/log   :", rejected_dir)

    if cross_class_conflicts:
        raise SystemExit(
            f"\nDitemukan {cross_class_conflicts} exact duplicate lintas kelas. "
            "Ini merupakan konflik label. Periksa raw_rejected/issues.csv sebelum split."
        )


if __name__ == "__main__":
    main()
