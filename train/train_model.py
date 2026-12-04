"""Latih MobileNetV3-Small (recipe dua tahap: AdamW, warmup+cosine, EMA, MixUp/CutMix), simpan checkpoint .pth."""
from __future__ import annotations
import argparse
import csv
import platform
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from sklearn.metrics import f1_score, recall_score
import config
from common import (build_model, class_counts, class_weights, device_for_training, make_loader,
                    save_json, set_seed, sha256, split_files, trunk_modules)
from recipe import ModelEMA, make_loss, mix_batch, warmup_cosine

CLASS_NAMES = list(config.CLASS_MAP.values())
LABELS = list(range(len(CLASS_NAMES)))
SELECTION = 'val_macro_f1 (naik); seri -> val_loss (turun)'


def train_one_epoch(model, loader, optimizer, scheduler, ema, loss_fn, device, rng):
    model.train()
    # Backbone pretrained: BN/dropout/stochastic-depth dalam mode inference pada semua tahap.
    for block in trunk_modules(model):
        block.eval()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        images, y_a, y_b, lam = mix_batch(images, labels, rng)
        logits = model(images)
        loss = lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b) if lam < 1.0 else loss_fn(logits, y_a)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        optimizer.step()
        scheduler.step()
        ema.update(model)
        total_loss += float(loss.detach()) * len(labels)
        # Pada batch campuran, akurasi dihitung terhadap label dominan.
        correct += int((logits.argmax(1) == (y_a if lam >= 0.5 else y_b)).sum())
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Validasi: tanpa optimizer/gradien. Loss tanpa bobot kelas agar mencerminkan distribusi val."""
    model.eval()
    total_loss = total = 0
    preds, targets = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += float(loss_fn(logits, labels)) * len(labels)
        total += len(labels)
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(labels.cpu().numpy())
    preds, targets = np.concatenate(preds), np.concatenate(targets)
    return dict(loss=total_loss / total, accuracy=float((preds == targets).mean()),
                macro_f1=float(f1_score(targets, preds, labels=LABELS, average='macro', zero_division=0)),
                recalls=recall_score(targets, preds, labels=LABELS, average=None, zero_division=0).tolist())


def is_better(current: dict, best: dict) -> bool:
    if best['state'] is None:
        return True
    if current['macro_f1'] > best['macro_f1'] + 1e-6:
        return True
    return abs(current['macro_f1'] - best['macro_f1']) <= 1e-6 and current['loss'] < best['loss'] - 1e-6


def train_stage(model, ema, name, epochs, patience, param_groups, train_loader, val_loader, device,
                history, best, train_loss_fn, val_loss_fn, rng):
    optimizer = AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)
    steps = epochs * len(train_loader)
    scheduler = warmup_cosine(optimizer, steps, config.WARMUP_EPOCHS * len(train_loader))
    ema.copy_from(model)  # EMA tahap ini mulai dari bobot terbaik tahap sebelumnya
    stalled = 0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, ema, train_loss_fn, device, rng)
        val = evaluate(ema.module, val_loader, val_loss_fn, device)  # checkpoint = bobot EMA
        row = dict(stage=name, epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                   val_loss=val['loss'], val_accuracy=val['accuracy'], val_macro_f1=val['macro_f1'],
                   learning_rate=optimizer.param_groups[0]['lr'], head_learning_rate=optimizer.param_groups[-1]['lr'])
        row.update({f'val_recall_{n}': r for n, r in zip(CLASS_NAMES, val['recalls'])})
        history.append(row)
        print(f'{name} epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val["loss"]:.4f} '
              f'val_acc={val["accuracy"]:.4f} val_macroF1={val["macro_f1"]:.4f}', flush=True)
        if is_better(val, best):
            best.update(loss=val['loss'], macro_f1=val['macro_f1'], accuracy=val['accuracy'],
                        recalls=val['recalls'], stage=name, epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()})
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                print(f'Early stopping {name} pada epoch {epoch}')
                break
    return best


def main():
    config.select_arch()  # harus sebelum default path dibaca
    parser = argparse.ArgumentParser(description='Training dua tahap (4 kelas) MobileNetV3-Small.')
    parser.add_argument('--arch', choices=list(config.ARCHITECTURES), default=config.ARCH)
    parser.add_argument('--dataset', type=Path, default=config.DATASET_DIR)
    parser.add_argument('--stage1-epochs', type=int, default=config.STAGE1_MAX_EPOCHS)
    parser.add_argument('--stage2-epochs', type=int, default=config.STAGE2_MAX_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    parser.add_argument('--workers', type=int, default=0, help='Default 0 aman di Windows')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--imbalance', choices=['weights', 'sampler', 'none'], default=config.IMBALANCE_MODE,
                        help='Penanganan ketimpangan kelas pada train (default: class weight pada loss)')
    parser.add_argument('--loss', choices=['ce', 'focal'], default=config.LOSS,
                        help='ce = cross-entropy + label smoothing (default, kalibrasi lebih baik); focal = fokus ke sampel sulit')
    parser.add_argument('--no-pretrained', action='store_true', help='Hanya untuk eksperimen offline; akurasi berbeda')
    args = parser.parse_args()
    if args.stage1_epochs < 1 or args.stage2_epochs < 0 or args.batch_size < 1:
        parser.error('stage1-epochs >= 1, stage2-epochs >= 0, batch-size >= 1')
    dataset = args.dataset.resolve()
    # Validasi seluruh split sebelum training, sehingga test tidak diam-diam hilang.
    for s in ('train', 'val', 'test'):
        split_files(dataset, s)
    set_seed()
    device = device_for_training(args.device)
    print('Arsitektur:', config.ARCH, '->', config.MODELS_DIR)
    print('Training device:', device)
    print('Dataset:', dataset)
    train_loader = make_loader(dataset, 'train', args.batch_size, args.workers, balance=args.imbalance)
    val_loader = make_loader(dataset, 'val', args.batch_size, args.workers)
    counts = class_counts(train_loader.dataset.targets)
    print('Jumlah train per kelas:', dict(zip(CLASS_NAMES, counts.tolist())), '| imbalance =', args.imbalance)
    weights = class_weights(train_loader.dataset.targets) if args.imbalance == 'weights' else None
    if weights is not None:
        print('Class weight:', dict(zip(CLASS_NAMES, [round(float(w), 3) for w in weights])))
    train_loss_fn = make_loss(args.loss, None if weights is None else weights.to(device))
    val_loss_fn = nn.CrossEntropyLoss()
    model = build_model(pretrained=not args.no_pretrained).to(device)
    for block in trunk_modules(model):
        for p in block.parameters():
            p.requires_grad = False
    best = {'loss': float('inf'), 'macro_f1': -1.0, 'accuracy': None, 'recalls': None,
            'stage': None, 'epoch': None, 'state': None}
    history = []
    ema = ModelEMA(model)
    rng = np.random.default_rng(config.SEED)
    head_params = [p for p in model.parameters() if p.requires_grad]
    best = train_stage(model, ema, 'feature_extraction', args.stage1_epochs, config.EARLY_STOPPING_PATIENCE_STAGE1,
                       [{'params': head_params, 'lr': config.STAGE1_LEARNING_RATE}], train_loader, val_loader,
                       device, history, best, train_loss_fn, val_loss_fn, rng)
    # Mulai fine-tuning dari checkpoint stage 1 terbaik (bukan state epoch terakhir).
    model.load_state_dict(best['state'])
    if args.stage2_epochs:
        trunk = trunk_modules(model)
        tuned = trunk if config.FINE_TUNE_LAST_N is None else trunk[-config.FINE_TUNE_LAST_N:]
        backbone_params = []
        for block in tuned:
            for layer in block.modules():
                frozen_bn = isinstance(layer, nn.BatchNorm2d)  # BN tetap beku (batch kecil)
                for p in layer.parameters(recurse=False):
                    p.requires_grad = not frozen_bn
                    if not frozen_bn:
                        backbone_params.append(p)
        best = train_stage(model, ema, 'fine_tuning', args.stage2_epochs, config.EARLY_STOPPING_PATIENCE_STAGE2,
                           [{'params': backbone_params, 'lr': config.STAGE2_BACKBONE_LR},
                            {'params': head_params, 'lr': config.STAGE2_HEAD_LR}], train_loader, val_loader,
                           device, history, best, train_loss_fn, val_loss_fn, rng)
    checkpoint = {
        'architecture': config.ARCH, 'model_state_dict': best['state'],
        'class_map': config.CLASS_MAP, 'image_size': [config.IMAGE_HEIGHT, config.IMAGE_WIDTH],
        'normalization': {'mean': list(config.IMAGE_MEAN), 'std': list(config.IMAGE_STD)},
        'pretrained': not args.no_pretrained, 'seed': config.SEED,
        'best_validation_loss': best['loss'], 'best_validation_macro_f1': best['macro_f1'],
        'selection_criterion': SELECTION, 'imbalance_mode': args.imbalance, 'loss': args.loss, 'ema_decay': config.EMA_DECAY,
        'best_stage': best['stage'], 'best_epoch': best['epoch'],
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Jangan biarkan hasil ekspor/kalibrasi lama tersisa setelah checkpoint baru dibuat.
    for old in (config.ONNX_MODEL, config.TFLITE_MODEL):
        old.unlink(missing_ok=True)
    for old in (config.REPORTS_DIR / 'onnx_export.json', config.REPORTS_DIR / 'tflite_export.json',
                config.CALIBRATION_JSON):
        old.unlink(missing_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.CHECKPOINT.with_suffix('.pth.tmp')
    torch.save(checkpoint, tmp)
    tmp.replace(config.CHECKPOINT)
    with (config.REPORTS_DIR / 'training_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    # Kurva training hanya berasal dari train/validation, bukan test.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(1, len(history) + 1), [r[f'train_{metric}'] for r in history], label=f'train_{metric}')
        ax.plot(range(1, len(history) + 1), [r[f'val_{metric}'] for r in history], label=f'val_{metric}')
        ax.set(xlabel='Epoch kumulatif', ylabel=metric, title=f'{config.ARCHITECTURES[config.ARCH]} {metric}')
        ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(config.REPORTS_DIR / f'training_{metric}.png', dpi=160); plt.close(fig)
    save_json(config.REPORTS_DIR / 'training_summary.json', {
        'architecture': config.ARCH, 'parameters': sum(p.numel() for p in model.parameters()),
        'checkpoint': str(config.CHECKPOINT), 'sha256': sha256(config.CHECKPOINT),
        'selection_criterion': SELECTION,
        'best_validation_loss': best['loss'], 'best_validation_macro_f1': best['macro_f1'],
        'best_validation_accuracy': best['accuracy'],
        'best_validation_recall': dict(zip(CLASS_NAMES, best['recalls'])),
        'best_stage': best['stage'], 'best_epoch': best['epoch'],
        'imbalance_mode': args.imbalance, 'loss': args.loss, 'ema_decay': config.EMA_DECAY,
        'train_class_counts': dict(zip(CLASS_NAMES, counts.tolist())),
        'class_weights': None if weights is None else dict(zip(CLASS_NAMES, weights.tolist())),
        'dataset': str(dataset), 'python': sys.version, 'torch': torch.__version__,
        'platform': platform.platform(), 'device': str(device), 'epochs_completed': len(history),
        'pretrained': not args.no_pretrained, 'test_split_used_for_training': False,
    })
    save_json(config.MODELS_DIR / 'labels.json', {'architecture': config.ARCH, 'labels': list(config.CLASS_MAP.values()),
        'codes': list(config.CLASS_MAP.keys()), 'size': [config.IMAGE_HEIGHT, config.IMAGE_WIDTH],
        'rgb': True, 'input_dtype': 'float32', 'pixel_range': [0, 255],
        'normalization_in_exported_graph': True, 'calibration': None})
    print('Checkpoint:', config.CHECKPOINT)
    print('History:', config.REPORTS_DIR / 'training_history.csv')


if __name__ == '__main__':
    main()
