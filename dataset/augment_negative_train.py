from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import sys
# Memungkinkan script dipanggil langsung dari subfolder dataset/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def get_images(folder: Path, include_augmented: bool = True) -> list[Path]:
    files = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )
    if not include_augmented:
        files = [path for path in files if not path.name.lower().startswith("aug_")]
    return files


def remove_previous_augmentations(folder: Path) -> int:
    removed = 0
    for path in get_images(folder, include_augmented=True):
        if path.name.lower().startswith("aug_"):
            path.unlink()
            removed += 1
    return removed


def mean_corner_color(image: Image.Image) -> tuple[int, int, int]:
    rgb = image.convert("RGB")
    width, height = rgb.size
    points = [
        rgb.getpixel((0, 0)),
        rgb.getpixel((width - 1, 0)),
        rgb.getpixel((0, height - 1)),
        rgb.getpixel((width - 1, height - 1)),
    ]
    return tuple(int(sum(channel) / len(points)) for channel in zip(*points))


def augment_image(source: Path, rng: random.Random) -> tuple[Image.Image, dict]:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")

    params: dict[str, object] = {}

    # Horizontal flip sesuai orientasi alami objek/lingkungan.
    do_flip = rng.random() < 0.35
    if do_flip:
        image = ImageOps.mirror(image)
    params["horizontal_flip"] = do_flip

    # Rotasi ringan.
    angle = rng.uniform(-15.0, 15.0)
    image = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=mean_corner_color(image),
    )
    params["rotation_degree"] = round(angle, 4)

    # Zoom ringan dengan crop pusat yang posisinya sedikit digeser.
    zoom = rng.uniform(1.00, 1.12)
    if zoom > 1.01:
        width, height = image.size
        crop_w = max(2, int(width / zoom))
        crop_h = max(2, int(height / zoom))
        max_x = max(0, width - crop_w)
        max_y = max(0, height - crop_h)
        center_x = max_x // 2
        center_y = max_y // 2
        jitter_x = int(max_x * 0.20)
        jitter_y = int(max_y * 0.20)
        left = min(max(0, center_x + rng.randint(-jitter_x, jitter_x)), max_x)
        top = min(max(0, center_y + rng.randint(-jitter_y, jitter_y)), max_y)
        image = image.crop((left, top, left + crop_w, top + crop_h)).resize(
            (width, height), Image.Resampling.LANCZOS
        )
    params["zoom_factor"] = round(zoom, 4)

    brightness = rng.uniform(0.78, 1.22)
    contrast = rng.uniform(0.85, 1.15)
    saturation = rng.uniform(0.88, 1.12)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    image = ImageEnhance.Color(image).enhance(saturation)
    params["brightness_factor"] = round(brightness, 4)
    params["contrast_factor"] = round(contrast, 4)
    params["saturation_factor"] = round(saturation, 4)

    blur_radius = 0.0
    if rng.random() < 0.15:
        blur_radius = rng.uniform(0.35, 1.10)
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    params["gaussian_blur_radius"] = round(blur_radius, 4)

    return image, params


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Menambah citra sintetis hanya pada dataset/train/04 sampai jumlah "
            "kelas bukan hama sama dengan kelas train target terbesar."
        )
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Opsional. Jika kosong, target = jumlah train terbesar pada kelas 01-03.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset.resolve()
    train_dir = dataset_dir / "train"
    negative_dir = train_dir / config.NEGATIVE_CLASS_CODE

    if not negative_dir.exists():
        raise FileNotFoundError(f"Folder kelas 04 tidak ditemukan: {negative_dir}")

    removed = remove_previous_augmentations(negative_dir)
    if removed:
        print(f"Menghapus {removed} augmentasi lama agar proses idempotent.")

    counts: dict[str, int] = {}
    for code in config.CLASS_MAP:
        folder = train_dir / code
        if not folder.exists():
            raise FileNotFoundError(f"Folder kelas train tidak ditemukan: {folder}")
        counts[code] = len(get_images(folder, include_augmented=False))

    positive_codes = [code for code in config.CLASS_MAP if code != config.NEGATIVE_CLASS_CODE]
    automatic_target = max(counts[code] for code in positive_codes)
    target_count = args.target_count or automatic_target

    if target_count < counts[config.NEGATIVE_CLASS_CODE]:
        raise ValueError(
            f"Target {target_count} lebih kecil dari jumlah original kelas 04 "
            f"({counts[config.NEGATIVE_CLASS_CODE]})."
        )

    source_images = get_images(negative_dir, include_augmented=False)
    if not source_images:
        raise RuntimeError("Tidak ada citra original pada dataset/train/04.")

    needed = target_count - len(source_images)

    print("=" * 78)
    print("AUGMENTASI KELAS 04 - BUKAN HAMA")
    print("=" * 78)
    for code in config.CLASS_MAP:
        print(f"Train {code}: {counts[code]} original")
    print(f"Target train/04 : {target_count}")
    print(f"Perlu dibuat    : {needed} citra sintetis")

    if needed == 0:
        print("Kelas 04 sudah mencapai target. Tidak ada file baru dibuat.")
        return

    rng = random.Random(config.SEED + 4004)

    # Untuk kebutuhan <= jumlah original, setiap sumber digunakan maksimal sekali.
    # Jika target lebih besar, sumber baru boleh berulang setelah satu siklus habis.
    source_cycle: list[Path] = []
    log_rows: list[dict] = []

    for index in range(1, needed + 1):
        if not source_cycle:
            source_cycle = source_images.copy()
            rng.shuffle(source_cycle)

        source = source_cycle.pop()
        augmented, params = augment_image(source, rng)
        output_name = f"aug_{index:04d}_from_{source.stem}.jpg"
        output_path = negative_dir / output_name
        augmented.save(output_path, format="JPEG", quality=95, subsampling=0)

        log_rows.append(
            {
                "output_file": output_name,
                "source_file": source.name,
                **params,
            }
        )

        if index % 50 == 0 or index == needed:
            print(f"  {index}/{needed}")

    log_path = dataset_dir / "negative_augmentation_log.csv"
    with log_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    final_count = len(get_images(negative_dir, include_augmented=True))
    print("\nAugmentasi selesai.")
    print(f"Original train/04 : {len(source_images)}")
    print(f"Synthetic train/04: {needed}")
    print(f"Total train/04    : {final_count}")
    print(f"Log               : {log_path}")
    print("Validation dan test tidak diubah.")


if __name__ == "__main__":
    main()
