from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from PIL import Image

DATASET_DIR = config.DATASET_DIR

SUPPORTED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "BMP",
    "GIF",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".jfif",
}


def main():
    print("=" * 80)
    print("AUDIT FORMAT CITRA DATASET")
    print("=" * 80)

    bad_files = []
    unsupported_files = []
    valid_files = []

    for split in ["train", "val", "test"]:
        for class_code in ["01", "02", "03", "04"]:

            folder = DATASET_DIR / split / class_code

            if not folder.exists():
                continue

            print(f"\n[{split}/{class_code}]")

            for path in sorted(folder.iterdir()):

                if not path.is_file():
                    continue

                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                try:
                    with Image.open(path) as img:
                        detected_format = img.format
                        img.verify()

                    # Buka ulang untuk memastikan pixel benar-benar
                    # dapat dibaca.
                    with Image.open(path) as img:
                        img.convert("RGB").load()

                    if detected_format not in SUPPORTED_IMAGE_FORMATS:
                        unsupported_files.append(
                            (path, detected_format)
                        )

                        print(
                            f"[UNSUPPORTED] {path} "
                            f"| format={detected_format}"
                        )
                    else:
                        valid_files.append(path)

                except Exception as exc:
                    bad_files.append(
                        (path, str(exc))
                    )

                    print(
                        f"[CORRUPT] {path} "
                        f"| {exc}"
                    )

    print("\n" + "=" * 80)
    print("HASIL")
    print("=" * 80)

    print(f"Valid PyTorch/Pillow : {len(valid_files)}")
    print(f"Unsupported      : {len(unsupported_files)}")
    print(f"Corrupt          : {len(bad_files)}")

    if unsupported_files:
        print("\nFILE FORMAT TIDAK DIDUKUNG:")
        for path, fmt in unsupported_files:
            print(
                f"- {path} | {fmt}"
            )

    if bad_files:
        print("\nFILE RUSAK:")
        for path, error in bad_files:
            print(
                f"- {path} | {error}"
            )

    if not unsupported_files and not bad_files:
        print("\nPASS - Semua citra dapat dibaca Pillow/PyTorch.")

    else:
        print(
            "\nDataset belum siap training."
        )


if __name__ == "__main__":
    main()