"""Konfigurasi tunggal dataset, training, dan kontrak inference mobile."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
CLEAN_RAW_DIR = DATA_DIR / 'raw_clean'
REJECTED_RAW_DIR = DATA_DIR / 'raw_rejected'
DATASET_DIR = DATA_DIR / 'dataset'
TRAIN_DIR = BASE_DIR / 'train'

# Satu-satunya arsitektur (torchvision, bobot pretrained ImageNet, input 224x224 RGB).
ARCHITECTURES = {
    'mobilenet_v3_small': 'MobileNetV3-Small',
}
DEFAULT_ARCH = 'mobilenet_v3_small'
ARCH = DEFAULT_ARCH
# Diisi oleh set_arch(): setiap arsitektur punya folder outputs/ dan reports/ sendiri.
MODELS_DIR = REPORTS_DIR = CHECKPOINT = ONNX_MODEL = TFLITE_MODEL = CALIBRATION_JSON = None


def set_arch(name: str) -> str:
    global ARCH, MODELS_DIR, REPORTS_DIR, CHECKPOINT, ONNX_MODEL, TFLITE_MODEL, CALIBRATION_JSON
    if name not in ARCHITECTURES:
        raise ValueError(f'Arsitektur tidak dikenal: {name}. Pilihan: {", ".join(ARCHITECTURES)}')
    ARCH = name
    MODELS_DIR = TRAIN_DIR / 'outputs' / name
    REPORTS_DIR = TRAIN_DIR / 'reports' / name
    CHECKPOINT = MODELS_DIR / f'{name}.pth'
    ONNX_MODEL = MODELS_DIR / f'{name}.onnx'
    TFLITE_MODEL = MODELS_DIR / f'{name}.tflite'
    CALIBRATION_JSON = REPORTS_DIR / 'calibration.json'
    return name


def select_arch(argv: list[str] | None = None) -> str:
    """Terapkan --arch dari command line SEBELUM argparse skrip membaca default path."""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    name = DEFAULT_ARCH
    for i, arg in enumerate(argv):
        if arg == '--arch' and i + 1 < len(argv):
            name = argv[i + 1]
        elif arg.startswith('--arch='):
            name = arg.split('=', 1)[1]
    return set_arch(name)


set_arch(DEFAULT_ARCH)

CLASS_MAP = {
    '01': 'penggerek_batang',
    '02': 'wereng_batang_cokelat',
    '03': 'walang_sangit',
    '04': 'bukan_hama',
}
DISPLAY_NAMES = {
    'penggerek_batang': 'Penggerek Batang',
    'wereng_batang_cokelat': 'Wereng Batang Cokelat',
    'walang_sangit': 'Walang Sangit',
    'bukan_hama': 'Bukan Hama',
}
NEGATIVE_CLASS_CODE = '04'
# Satu-satunya daftar ekstensi; dipakai cleaning, split, augmentasi, dan audit.
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif', '.jfif'}
# Deteksi near-duplicate (dHash 16x16 = 256 bit; jarak Hamming <= ambang => satu grup).
# Grup tidak boleh terpecah ke train/val/test. Sesuaikan dengan melihat near_duplicate_pairs.csv.
NEAR_DUP_HASH_SIZE = 16
NEAR_DUP_MAX_DISTANCE = 20
# Split mengelompokkan pada ambang + margin, karena audit menghash JPEG hasil re-encode
# (jarak bisa bergeser beberapa bit dari hash file sumber).
NEAR_DUP_SPLIT_MARGIN = 6
TRAIN_RATIO = .70
VAL_RATIO = .15
TEST_RATIO = .15
SEED = 42
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
CHANNELS = 3
IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)
# RGB ImageNet pretrained backbone
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 16
# --- Recipe training dua tahap ---
# Tahap 1: backbone beku, hanya head. Tahap 2: seluruh backbone dibuka (BatchNorm tetap beku)
# dengan learning rate diskriminatif (backbone lebih kecil dari head).
STAGE1_MAX_EPOCHS = 15
STAGE2_MAX_EPOCHS = 40
STAGE1_LEARNING_RATE = 1e-3
STAGE2_BACKBONE_LR = 1e-4
STAGE2_HEAD_LR = 3e-4
WEIGHT_DECAY = 1e-2          # AdamW (decoupled)
WARMUP_EPOCHS = 1            # linear warmup per tahap, lalu cosine decay ke LR_MIN_FACTOR * lr
LR_MIN_FACTOR = 0.01
GRAD_CLIP_NORM = 5.0
FINE_TUNE_LAST_N = None      # None = seluruh blok backbone; int = hanya N blok terakhir
DROPOUT_RATE = 0.25
EARLY_STOPPING_PATIENCE_STAGE1 = 5
EARLY_STOPPING_PATIENCE_STAGE2 = 10
# EMA bobot: checkpoint dipilih dari model EMA (lebih stabil pada dataset kecil).
EMA_DECAY = 0.998
# Regularisasi
LABEL_SMOOTHING = 0.1
MIX_PROB = 0.5               # peluang satu batch memakai MixUp atau CutMix (0 = nonaktif)
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
FOCAL_GAMMA = 2.0            # dipakai bila --loss focal
LOSS = 'ce'                  # 'ce' (label smoothing + class weight) | 'focal'
# Augmentasi train (hanya split train)
AUG_CROP_SCALE = (0.6, 1.0)  # RandomResizedCrop; tidak terlalu kecil agar hama tidak terpotong
AUG_CROP_RATIO = (0.8, 1.25)
AUG_ROTATION = 25
AUG_VFLIP_P = 0.2
AUG_COLOR_JITTER = (0.3, 0.3, 0.2, 0.02)  # brightness, contrast, saturation, hue
RANDAUGMENT_OPS = 2
RANDAUGMENT_MAGNITUDE = 7
RANDOM_ERASING_P = 0.25
TFLITE_NUM_THREADS = 2
# Penanganan ketimpangan kelas saat training: 'weights' | 'sampler' | 'none'
IMBALANCE_MODE = 'weights'
# Paritas antar format (argmax) minimal; di bawah ini pipeline GAGAL.
MIN_PARITY_AGREEMENT = 0.99
PARITY_REAL_IMAGES = 100
# Kalibrasi + ambang confidence (dipilih di VALIDATION, dievaluasi sekali di test).
CALIBRATION_TARGET_ACCURACY = 0.95
CALIBRATION_MIN_COVERAGE = 0.50
BOOTSTRAP_SAMPLES = 1000
