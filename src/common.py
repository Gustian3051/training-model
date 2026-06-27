from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from sklearn.metrics import accuracy_score, f1_score


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def normalize_model_name(model_name: str) -> str:
    """Normalisasi nama arsitektur agar config/checkpoint tetap konsisten.

    Target utama penelitian:
    - mobilenetv3_small
    - efficientnet_b0
    - shufflenetv2_x1_0

    Alias lama tetap diterima agar checkpoint/script sebelumnya tidak langsung rusak.
    """
    name = str(model_name).strip().lower().replace("-", "_")
    aliases = {
        "mobilenet_v3_small": "mobilenetv3_small",
        "mobile_net_v3_small": "mobilenetv3_small",
        "mobilenetv3_small": "mobilenetv3_small",
        "efficientnet_b0": "efficientnet_b0",
        "efficient_net_b0": "efficientnet_b0",
        "efficientnetb0": "efficientnet_b0",
        "efficientnet_v2_s": "efficientnetv2_s",
        "efficientnetv2_s": "efficientnetv2_s",
        "shuffle_net_v2_x1_0": "shufflenetv2_x1_0",
        "shufflenet_v2_x1_0": "shufflenetv2_x1_0",
        "shufflenetv2_x1_0": "shufflenetv2_x1_0",
    }
    return aliases.get(name, name)


DEFAULT_COMPARISON_ARCHITECTURES = [
    "mobilenetv3_small",
    "efficientnet_b0",
    "shufflenetv2_x1_0",
]


@dataclass
class TrainResult:
    version: str
    model_name: str
    best_val_f1: float
    best_checkpoint: str
    final_checkpoint: str
    history_path: str
    labels_path: str
    train_seconds: float
    num_classes: int
    classes: List[str]


def set_seed(seed: int = 46, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic

    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_diagnostics() -> Dict[str, object]:
    """Informasi ringkas CUDA untuk memastikan training memakai GPU NVIDIA."""
    info: Dict[str, object] = {
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update({
            "current_device_index": idx,
            "gpu_name": torch.cuda.get_device_name(idx),
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        })
    return info


def print_cuda_diagnostics() -> None:
    info = cuda_diagnostics()
    print("CUDA/GPU diagnostics:")
    for key, value in info.items():
        print(f"  - {key}: {value}")
    if not info.get("cuda_available"):
        print(
            "  WARNING: CUDA belum aktif. Training tetap berjalan di CPU, "
            "tetapi tidak memakai NVIDIA GPU."
        )


class FixedClassImageFolder(datasets.ImageFolder):
    """ImageFolder dengan urutan class tetap.

    Default ImageFolder mengurutkan folder secara alfabetis. Untuk deployment mobile,
    urutan label harus stabil dan sama dengan label.txt.
    """

    def __init__(self, root: str | Path, class_names: Sequence[str], transform=None):
        self.fixed_class_names = list(class_names)
        super().__init__(str(root), transform=transform)

    def find_classes(self, directory: str):  # type: ignore[override]
        missing = [c for c in self.fixed_class_names if not (Path(directory) / c).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"Folder class tidak ditemukan di {directory}: {missing}. "
                "Pastikan struktur dataset sudah benar."
            )
        classes = list(self.fixed_class_names)
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        return classes, class_to_idx


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_labels(class_names: Sequence[str], output_dir: str | Path) -> Tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    label_txt = out / "label.txt"
    label_json = out / "labels.json"

    label_txt.write_text("\n".join(class_names) + "\n", encoding="utf-8")
    save_json(list(class_names), label_json)
    return label_txt, label_json


def dataset_distribution(dataset_dir: str | Path, class_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    dataset_dir = Path(dataset_dir)
    for split in ["train", "val", "test"]:
        split_dir = dataset_dir / split
        total = 0
        for cls in class_names:
            cls_dir = split_dir / cls
            count = 0
            if cls_dir.is_dir():
                count = sum(1 for p in cls_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
            rows.append({"split": split, "class": cls, "count": count})
            total += count
        rows.append({"split": split, "class": "__TOTAL__", "count": total})
    return pd.DataFrame(rows)


def print_distribution_and_warnings(
    dist: pd.DataFrame,
    class_names: Sequence[str],
    expected_per_class: Optional[Dict[str, int]] = None,
) -> None:
    """Cetak distribusi dataset dan validasi per-class.

    Dataset penelitian ini berisi 1000/213/213 gambar PER CLASS.
    Fungsi ini sengaja tidak membandingkan nilai tersebut dengan total split
    agar tidak muncul warning salah seperti expected=1000 actual=4000.
    """
    print(dist.to_string(index=False))
    if not expected_per_class:
        return

    for split, expected in expected_per_class.items():
        split_rows = dist[(dist["split"] == split) & (dist["class"] != "__TOTAL__")]
        total_expected = expected * len(class_names)
        total_actual = int(dist[(dist["split"] == split) & (dist["class"] == "__TOTAL__")]["count"].sum())

        if total_actual != total_expected:
            print(
                f"WARNING: total {split} expected={total_expected} "
                f"({expected} per class x {len(class_names)} class), actual={total_actual}."
            )

        for _, row in split_rows.iterrows():
            actual = int(row["count"])
            if actual != expected:
                print(
                    f"WARNING: {split}/{row['class']} expected={expected} per class, "
                    f"actual={actual}."
                )


class CLAHETransform:
    """CLAHE ringan untuk variasi pencahayaan daun/gambar sawah.

    Dipakai hanya pada training v2, bukan sebagai preprocessing wajib deployment.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if cv2 is None:
            return img
        arr = np.array(img.convert("RGB"))
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        l2 = clahe.apply(l)
        merged = cv2.merge((l2, a, b))
        rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        return Image.fromarray(rgb)


def build_transforms(mode: str, img_size: int, mean: Sequence[float], std: Sequence[float]):
    """Membangun transform untuk v1/v2.

    v1: standard augmentation.
    v2: optimized augmentation untuk robustness, tetapi val/test tetap sama dengan deployment.
    """
    normalize = transforms.Normalize(mean=mean, std=std)

    if mode == "v1_train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            normalize,
        ])

    if mode == "v2_train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomApply([CLAHETransform(clip_limit=2.0)], p=0.35),
            transforms.RandomResizedCrop(img_size, scale=(0.78, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.015),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.18, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"),
            normalize,
        ])

    if mode in {"val", "test", "convert"}:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])

    if mode == "tflite_representative":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    raise ValueError(f"Unknown transform mode: {mode}")


def make_dataloaders(
    dataset_dir: str | Path,
    class_names: Sequence[str],
    img_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    train_mode: str,
    batch_size: int,
    num_workers: Optional[int] = None,
):
    dataset_dir = Path(dataset_dir)
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)

    train_ds = FixedClassImageFolder(
        dataset_dir / "train",
        class_names=class_names,
        transform=build_transforms(train_mode, img_size, mean, std),
    )
    val_ds = FixedClassImageFolder(
        dataset_dir / "val",
        class_names=class_names,
        transform=build_transforms("val", img_size, mean, std),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return train_ds, val_ds, train_loader, val_loader


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model_name = normalize_model_name(model_name)
    if model_name == "mobilenetv3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=0.20),
            nn.Linear(256, num_classes),
        )
        return model

    if model_name == "shufflenetv2_x1_0":
        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        model = models.shufflenet_v2_x1_0(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.20), nn.Linear(in_features, num_classes))
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_classes),
        )
        return model

    if model_name == "efficientnetv2_s":
        # Backward compatibility untuk checkpoint lama.
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_classes),
        )
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    model_name = normalize_model_name(model_name)
    for param in model.parameters():
        param.requires_grad = False
    if model_name == "mobilenetv3_small":
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif model_name == "shufflenetv2_x1_0":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif model_name in {"efficientnet_b0", "efficientnetv2_s"}:
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, model_name: str, optimized: bool = False) -> None:
    """Fine-tuning bertahap. v2 membuka sedikit lebih banyak layer."""
    model_name = normalize_model_name(model_name)
    if model_name == "mobilenetv3_small":
        for param in model.features[-6 if optimized else -4:].parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif model_name == "shufflenetv2_x1_0":
        for block in [model.stage3, model.stage4, model.conv5]:
            for param in block.parameters():
                param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
    elif model_name in {"efficientnet_b0", "efficientnetv2_s"}:
        for param in model.features[-5 if optimized else -3:].parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def class_weights_from_dataset(dataset: datasets.ImageFolder, device: torch.device) -> torch.Tensor:
    targets = np.array(dataset.targets)
    counts = np.bincount(targets, minlength=len(dataset.classes)).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None, label_smoothing: float = 0.03):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


class ModelEMA:
    """EMA sederhana tanpa dependency timm."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        import copy
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.20):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], float(lam)


def mixup_loss(criterion, pred, y_a, y_b, lam: float):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def evaluate_torch_model(model: nn.Module, loader: DataLoader, device: torch.device, criterion=None):
    model.eval()
    total_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[np.ndarray] = []

    with torch.inference_mode():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader.dataset)) if criterion is not None else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return avg_loss, macro_f1, np.array(y_true), np.array(y_pred), np.array(y_prob)


def checkpoint_payload(model: nn.Module, model_name: str, class_names: Sequence[str], extra: Optional[Dict] = None) -> Dict:
    model_name = normalize_model_name(model_name)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": model_name,
        "class_names": list(class_names),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        payload.update(extra)
    return payload


def load_checkpoint_state(path: str | Path):
    ckpt = torch.load(str(path), map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], ckpt
    return ckpt, {}


def train_stage(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion,
    device: torch.device,
    epochs: int,
    output_dir: Path,
    version: str,
    model_name: str,
    class_names: Sequence[str],
    stage_name: str,
    patience_limit: int,
    use_amp: bool = True,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    use_mixup: bool = False,
    mixup_alpha: float = 0.20,
    ema: Optional[ModelEMA] = None,
):
    model_name = normalize_model_name(model_name)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "train_f1": [], "val_f1": [], "lr": []}
    best_val_f1 = -1.0
    best_path = output_dir / f"{version}_best_{model_name}_{stage_name}.pth"
    patience = 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_true: List[int] = []
        train_pred: List[int] = []
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, labels) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                if use_mixup:
                    imgs2, y_a, y_b, lam = mixup_batch(imgs, labels, mixup_alpha)
                    logits = model(imgs2)
                    loss = mixup_loss(criterion, logits, y_a, y_b, lam)
                else:
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            should_step = step % grad_accum_steps == 0 or step == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            probs = torch.softmax(logits.detach(), dim=1)
            preds = probs.argmax(dim=1)
            train_true.extend(labels.detach().cpu().numpy().tolist())
            train_pred.extend(preds.detach().cpu().numpy().tolist())
            train_loss_sum += loss.item() * grad_accum_steps * labels.size(0)

        if scheduler is not None:
            scheduler.step()

        eval_model = ema.ema if ema is not None else model
        val_loss, val_f1, val_true, val_pred, _ = evaluate_torch_model(eval_model, val_loader, device, criterion)
        train_loss = train_loss_sum / max(1, len(train_loader.dataset))
        train_acc = accuracy_score(train_true, train_pred) if train_true else 0.0
        val_acc = accuracy_score(val_true, val_pred) if len(val_true) else 0.0
        train_f1 = f1_score(train_true, train_pred, average="macro", zero_division=0)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["train_f1"].append(float(train_f1))
        history["val_f1"].append(float(val_f1))
        history["lr"].append(float(current_lr))

        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = float(val_f1)
            patience = 0
            torch.save(
                checkpoint_payload(eval_model, model_name, class_names, {"version": version, "stage": stage_name, "best_val_f1": best_val_f1}),
                best_path,
            )
        else:
            patience += 1

        print(
            f"[{version}][{model_name}][{stage_name}] "
            f"epoch={epoch}/{epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_f1={train_f1:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} best={best_val_f1:.4f} "
            f"lr={current_lr:.8f} patience={patience}/{patience_limit}"
        )

        if patience >= patience_limit:
            print(f"Early stopping on {stage_name}.")
            break

    # load best state into training model
    state, _ = load_checkpoint_state(best_path)
    model.load_state_dict(state, strict=True)
    if ema is not None:
        ema.ema.load_state_dict(state, strict=True)
    return best_path, best_val_f1, history
