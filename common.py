"""Utilitas bersama agar label, transformasi, dan evaluasi konsisten."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

import config
import reliability


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for_training(spec: str = 'auto') -> torch.device:
    if spec == 'auto':
        spec = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(spec)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA dipilih tetapi tidak tersedia')
    return device


def _cpu_name() -> str:
    """Nama CPU yang terbaca manusia (bukan hanya 'Intel64 Family 6 ...')."""
    import platform
    try:
        if platform.system() == 'Windows':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
                return str(winreg.QueryValueEx(k, 'ProcessorNameString')[0]).strip()
        if platform.system() == 'Linux':
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
        if platform.system() == 'Darwin':
            import subprocess
            return subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    except Exception:
        pass
    return platform.processor() or 'tidak diketahui'


def machine_info() -> dict:
    """Spesifikasi mesin saat ini; disimpan bersama hasil evaluasi agar dashboard menampilkan lingkungan sebenarnya."""
    import os
    import platform
    info = {'os': platform.platform(), 'cpu': _cpu_name(), 'cpu_logical_cores': os.cpu_count(),
            'python': platform.python_version(), 'torch': torch.__version__,
            'gpus': [], 'onnxruntime': None, 'onnxruntime_providers': []}
    try:
        import psutil
        info['cpu_physical_cores'] = psutil.cpu_count(logical=False)
        info['ram_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    if torch.cuda.is_available():
        info['gpus'] = [f'{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GB)'
                        for i in range(torch.cuda.device_count())]
    try:
        import onnxruntime as ort
        info['onnxruntime'] = ort.__version__
        info['onnxruntime_providers'] = ort.get_available_providers()
    except Exception:
        pass
    return info


def make_ort_session(model_path, provider: str = 'cpu', threads: int | None = None):
    """Buat sesi ONNX Runtime. provider: 'cpu' (default, hasil laporan), 'cuda' (wajib ada), atau 'auto'.

    Mengembalikan (sesi, label) dengan label dari provider yang BENAR-BENAR dipakai sesi
    ('CPU' atau 'GPU (CUDA)'); ONNX Runtime bisa diam-diam jatuh ke CPU bila pustaka CUDA gagal dimuat.
    """
    import onnxruntime as ort
    available = ort.get_available_providers()
    if provider == 'cuda' and 'CUDAExecutionProvider' not in available:
        raise RuntimeError('Provider cuda dipilih tetapi CUDAExecutionProvider tidak tersedia di onnxruntime '
                           f'(tersedia: {available}). Pasang onnxruntime-gpu (lihat README, bagian GPU NVIDIA).')
    use_cuda = provider == 'cuda' or (provider == 'auto' and 'CUDAExecutionProvider' in available)
    providers = (['CUDAExecutionProvider'] if use_cuda else []) + ['CPUExecutionProvider']
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    actual = sess.get_providers()[0]
    if provider == 'cuda' and actual != 'CUDAExecutionProvider':
        raise RuntimeError('CUDAExecutionProvider gagal dimuat (cek driver NVIDIA dan CUDA/cuDNN yang cocok dengan onnxruntime-gpu).')
    return sess, ('GPU (CUDA)' if actual == 'CUDAExecutionProvider' else 'CPU')


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def split_files(dataset_dir: Path, split: str) -> tuple[list[Path], list[int]]:
    paths, targets = [], []
    for idx, code in enumerate(config.CLASS_MAP):
        folder = dataset_dir / split / code
        if not folder.is_dir():
            raise FileNotFoundError(f'Folder kelas tidak ada: {folder}')
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)
        if not images:
            raise ValueError(f'Folder kelas kosong: {folder}')
        paths.extend(images)
        targets.extend([idx] * len(images))
    return paths, targets


class RiceImageDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str, augment: bool = False):
        self.paths, self.targets = split_files(dataset_dir, split)
        size = (config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
        if augment:
            steps = [
                transforms.RandomResizedCrop(size, scale=config.AUG_CROP_SCALE, ratio=config.AUG_CROP_RATIO,
                                             interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(config.AUG_VFLIP_P),
                transforms.RandomRotation(config.AUG_ROTATION),
                transforms.ColorJitter(*config.AUG_COLOR_JITTER),
                transforms.RandAugment(num_ops=config.RANDAUGMENT_OPS, magnitude=config.RANDAUGMENT_MAGNITUDE),
            ]
            tail = [transforms.RandomErasing(p=config.RANDOM_ERASING_P, scale=(0.02, 0.12), value=0)]
        else:
            steps, tail = [transforms.Resize(size)], []
        self.transform = transforms.Compose([*steps, transforms.ToTensor(),
            transforms.Normalize(config.IMAGE_MEAN, config.IMAGE_STD), *tail])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            image = self.transform(im)
        return image, self.targets[idx]


def class_counts(targets) -> np.ndarray:
    return np.bincount(np.asarray(targets, dtype=np.int64), minlength=len(config.CLASS_MAP))


def class_weights(targets) -> torch.Tensor:
    """Bobot invers frekuensi (rata-rata 1 per sampel); kelas kosong sudah ditolak split_files."""
    counts = class_counts(targets).astype(np.float64)
    return torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)


def make_loader(dataset_dir: Path, split: str, batch_size: int, workers: int = 0, balance: str = 'none'):
    """balance='sampler' hanya berlaku untuk train: oversampling kelas minoritas per batch."""
    dataset = RiceImageDataset(dataset_dir, split, augment=split == 'train')
    sampler = None
    if split == 'train' and balance == 'sampler':
        per_class = 1.0 / class_counts(dataset.targets)
        sampler = WeightedRandomSampler(per_class[np.asarray(dataset.targets)].tolist(),
                                        num_samples=len(dataset), replacement=True,
                                        generator=torch.Generator().manual_seed(config.SEED))
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == 'train' and sampler is None,
                      sampler=sampler, num_workers=workers, pin_memory=torch.cuda.is_available())


def build_model(pretrained: bool = False, arch: str | None = None) -> nn.Module:
    """MobileNetV3-Small dengan head 4 kelas."""
    arch = arch or config.ARCH
    k = len(config.CLASS_MAP)
    if arch != 'mobilenet_v3_small':
        raise ValueError(f'Arsitektur tidak dikenal: {arch}')
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    # Head asli: Linear(576->1024) / Hardswish / Dropout / Linear(1024->1000).
    model.classifier[2] = nn.Dropout(p=config.DROPOUT_RATE)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, k)
    return model


def trunk_modules(model: nn.Module, arch: str | None = None) -> list[nn.Module]:
    """Blok backbone berurutan (di luar head) untuk freeze/fine-tune."""
    return list(model.features.children())


def load_checkpoint(path: Path, device: str | torch.device = 'cpu'):
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint belum tersedia: {path} (jalankan training)')
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('architecture') != config.ARCH:
        raise ValueError(f'Arsitektur checkpoint ({checkpoint.get("architecture")}) tidak sesuai '
                         f'--arch ({config.ARCH})')
    if checkpoint.get('class_map') != config.CLASS_MAP:
        raise ValueError('Urutan kelas dalam checkpoint berbeda dengan config.py')
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    return model, checkpoint


class RawPixelModel(nn.Module):
    """Satu kontrak ONNX/TFLite: pixel RGB float32 0..255, NCHW pada ONNX.

    onnx2tf biasanya mengubah input 4D ONNX NCHW menjadi TFLite NHWC.
    Normalisasi RGB ImageNet dilakukan DI DALAM graph.
    """
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('mean', torch.tensor(config.IMAGE_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(config.IMAGE_STD).view(1, 3, 1, 1))

    def forward(self, image):
        norm = (image / 255.0 - self.mean) / self.std
        return torch.softmax(self.backbone(norm), dim=1)


def image_raw_nchw(path: Path) -> np.ndarray:
    """Interpolasi bilinear Pillow, cocok dengan Resize TorchVision."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im = im.resize((config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None, ...]


def load_calibration(checkpoint: Path) -> dict | None:
    """Baca calibration.json; tolak bila bukan milik checkpoint ini."""
    path = config.CALIBRATION_JSON
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('checkpoint_sha256') != sha256(checkpoint):
        raise RuntimeError('calibration.json bukan milik checkpoint ini; jalankan train/calibrate.py ulang')
    return data


def calculate_metrics(y_true, probabilities, paths, output_dir: Path, model_name: str,
                      extra: dict | None = None, calibration: dict | None = None):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = list(config.CLASS_MAP.values())
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.shape != (len(y_true), len(names)) or not np.all(np.isfinite(probs)):
        raise ValueError(f'Output probabilitas tidak valid: {probs.shape}')
    preds = np.argmax(probs, axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = dict(samples=int(len(y_true)), accuracy=float(accuracy_score(y_true, preds)),
        macro_precision=float(precision_score(y_true,preds,average='macro',zero_division=0)),
        macro_recall=float(recall_score(y_true,preds,average='macro',zero_division=0)),
        macro_f1=float(f1_score(y_true,preds,average='macro',zero_division=0)),
        weighted_f1=float(f1_score(y_true,preds,average='weighted',zero_division=0)))
    # Metrik berorientasi tujuan (3 hama vs bukan hama) + interval kepercayaan bootstrap.
    neg_idx = list(config.CLASS_MAP).index(config.NEGATIVE_CLASS_CODE)
    k = len(names)
    cm_arr = reliability.confusion(y_true, preds, k)
    for key, val in reliability.scalar_metrics(cm_arr, names, neg_idx).items():
        metrics.setdefault(key, val)
    metrics.update(reliability.bootstrap_ci(y_true, preds, names, neg_idx,
                                            n_boot=config.BOOTSTRAP_SAMPLES, seed=config.SEED))
    conf = probs.max(axis=1)
    correct = (preds == y_true).astype(float)
    metrics['nll_uncalibrated'] = reliability.nll(probs, y_true)
    metrics['ece_uncalibrated'] = reliability.expected_calibration_error(conf, correct)
    cal_conf = accepted = None
    if calibration:
        T = float(calibration['temperature'])
        thr = calibration.get('confidence_threshold')
        cal_conf = reliability.softmax_t(probs, T).max(axis=1)
        metrics.update(calibration_temperature=T,
                       nll_calibrated=reliability.nll(probs, y_true, T),
                       ece_calibrated=reliability.expected_calibration_error(cal_conf, correct))
        if thr is not None:
            accepted = cal_conf >= float(thr)
            neg_rows = y_true == neg_idx
            pest_rows = ~neg_rows
            metrics.update(
                confidence_threshold=float(thr),
                coverage=float(accepted.mean()),
                selective_accuracy=float(correct[accepted].mean()) if accepted.any() else float('nan'),
                # Bukan hama yang LOLOS ambang sebagai hama (alarm palsu setelah penolakan).
                negative_false_alarm_rate_thresholded=float(
                    (accepted & (preds != neg_idx))[neg_rows].mean()) if neg_rows.any() else float('nan'),
                # Hama yang ditolak (tidak diberi label) oleh ambang.
                pest_rejected_rate=float((~accepted)[pest_rows].mean()) if pest_rows.any() else float('nan'),
            )
    metrics.update(extra or {})
    metrics.setdefault('machine', machine_info())
    metrics = reliability.nan_to_none(metrics)
    save_json(output_dir / f'{model_name}_metrics.json', metrics)
    report = classification_report(y_true,preds,labels=list(range(len(names))),target_names=names,zero_division=0,output_dict=True)
    import pandas as pd
    pd.DataFrame(report).T.to_csv(output_dir / f'{model_name}_classification_report.csv',encoding='utf-8-sig')
    cm = confusion_matrix(y_true,preds,labels=list(range(len(names))))
    pd.DataFrame(cm,index=names,columns=names).to_csv(output_dir / f'{model_name}_confusion_matrix.csv',encoding='utf-8-sig')
    rows=[]
    for i, (p,actual,guess) in enumerate(zip(paths,y_true,preds)):
        row={'filepath':str(Path(p).resolve()),'true_index':int(actual),'pred_index':int(guess),'confidence':float(probs[i,guess])}
        row.update({f'prob_{name}':float(probs[i,j]) for j,name in enumerate(names)})
        if cal_conf is not None:
            row['calibrated_confidence']=float(cal_conf[i])
        if accepted is not None:
            row['accepted']=bool(accepted[i])
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir/f'{model_name}_predictions.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(7,6))
    ax.imshow(cm)
    ax.set(xticks=range(len(names)),yticks=range(len(names)),xticklabels=names,yticklabels=names,xlabel='Prediksi',ylabel='Aktual',title=f'Confusion Matrix {model_name}')
    plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
    for i in range(len(names)):
        for j in range(len(names)):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(output_dir/f'{model_name}_confusion_matrix.png',dpi=160);plt.close(fig)
    return metrics
