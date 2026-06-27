from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch

from configs.config import (
    ARCHITECTURES,
    CLASS_NAMES,
    DATASET_DIR,
    EXPECTED_PER_CLASS_DISTRIBUTION,
    GPU_SAFE_BATCH_SIZE,
    GPU_SAFE_NUM_WORKERS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    OUTPUT_ROOT,
    SEED,
)
from src.common import (
    FocalLoss,
    ModelEMA,
    build_model,
    checkpoint_payload,
    class_weights_from_dataset,
    count_trainable_params,
    cuda_diagnostics,
    dataset_distribution,
    freeze_backbone,
    get_device,
    load_checkpoint_state,
    make_dataloaders,
    normalize_model_name,
    print_cuda_diagnostics,
    print_distribution_and_warnings,
    save_json,
    save_labels,
    set_seed,
    train_stage,
    unfreeze_last_blocks,
)

# =========================================================
# V2 OPTIMIZED TRAINING
# - Versi utama untuk membandingkan MobileNetV3-Small, EfficientNet-B0, ShuffleNetV2
# - Stronger augmentation khusus training
# - Focal Loss + class weight
# - EMA
# - MixUp ringan pada fine tuning
# - Grad accumulation + AMP untuk GPU kecil seperti GTX 1050 Ti
# =========================================================

VERSION = "v2_optimized"
DEFAULT_HEAD_EPOCHS = 15
DEFAULT_FINE_EPOCHS = 35
DEFAULT_EARLY_STOPPING = 9
HEAD_LR = 8e-4
FINE_LR = 4e-5
WEIGHT_DECAY = 1.5e-4
DEFAULT_GRAD_ACCUM_STEPS = 2
EMA_DECAY = 0.998
MIXUP_ALPHA = 0.15


def parse_args():
    parser = argparse.ArgumentParser(description="Training optimized V2 untuk perbandingan arsitektur CNN.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_ROOT / VERSION))
    parser.add_argument("--models", nargs="*", default=None, help="Contoh: --models mobilenetv3_small efficientnet_b0 shufflenetv2_x1_0")
    parser.add_argument("--batch-size", type=int, default=GPU_SAFE_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=GPU_SAFE_NUM_WORKERS)
    parser.add_argument("--head-epochs", type=int, default=DEFAULT_HEAD_EPOCHS)
    parser.add_argument("--fine-epochs", type=int, default=DEFAULT_FINE_EPOCHS)
    parser.add_argument("--early-stopping", type=int, default=DEFAULT_EARLY_STOPPING)
    parser.add_argument("--grad-accum-steps", type=int, default=DEFAULT_GRAD_ACCUM_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--amp", choices=["auto", "on", "off"], default="auto", help="AMP menghemat VRAM GPU. Gunakan --amp off jika GPU lama bermasalah.")
    parser.add_argument("--no-pretrained", action="store_true", help="Matikan pretrained ImageNet.")
    return parser.parse_args()


def use_amp_flag(choice: str, device: torch.device) -> bool:
    if choice == "off":
        return False
    if choice == "on":
        return True
    return device.type == "cuda"


def train_one_model(model_name: str, args, device: torch.device, output_dir: Path):
    model_name = normalize_model_name(model_name)
    start = time.time()
    print("=" * 80)
    print(f"TRAINING {VERSION} - {model_name}")
    print("=" * 80)

    train_ds, val_ds, train_loader, val_loader = make_dataloaders(
        args.dataset_dir,
        class_names=CLASS_NAMES,
        img_size=IMG_SIZE,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        train_mode="v2_train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=not args.no_pretrained).to(device)
    weights = class_weights_from_dataset(train_ds, device)
    criterion = FocalLoss(gamma=2.0, weight=weights, label_smoothing=0.03)
    ema = ModelEMA(model, decay=EMA_DECAY)
    use_amp = use_amp_flag(args.amp, device)

    freeze_backbone(model, model_name)
    print(f"Trainable params - head: {count_trainable_params(model):,}")
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.head_epochs))
    head_path, head_f1, head_history = train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        epochs=args.head_epochs,
        output_dir=output_dir,
        version=VERSION,
        model_name=model_name,
        class_names=CLASS_NAMES,
        stage_name="head",
        patience_limit=args.early_stopping,
        use_amp=use_amp,
        grad_accum_steps=args.grad_accum_steps,
        use_mixup=False,
        ema=ema,
    )

    state, _ = load_checkpoint_state(head_path)
    model.load_state_dict(state, strict=True)
    ema = ModelEMA(model, decay=EMA_DECAY)

    unfreeze_last_blocks(model, model_name, optimized=True)
    print(f"Trainable params - fine: {count_trainable_params(model):,}")
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=FINE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.fine_epochs))
    fine_path, fine_f1, fine_history = train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        epochs=args.fine_epochs,
        output_dir=output_dir,
        version=VERSION,
        model_name=model_name,
        class_names=CLASS_NAMES,
        stage_name="fine",
        patience_limit=args.early_stopping,
        use_amp=use_amp,
        grad_accum_steps=args.grad_accum_steps,
        use_mixup=True,
        mixup_alpha=MIXUP_ALPHA,
        ema=ema,
    )

    state, _ = load_checkpoint_state(fine_path)
    model.load_state_dict(state, strict=True)
    final_path = output_dir / f"{VERSION}_final_{model_name}.pth"
    torch.save(
        checkpoint_payload(model, model_name, CLASS_NAMES, {"version": VERSION, "best_val_f1": fine_f1}),
        final_path,
    )

    history = {"head": head_history, "fine": fine_history}
    history_path = output_dir / f"{VERSION}_history_{model_name}.json"
    save_json(history, history_path)

    elapsed = time.time() - start
    result = {
        "version": VERSION,
        "model_name": model_name,
        "best_head_f1": head_f1,
        "best_fine_f1": fine_f1,
        "best_checkpoint": str(fine_path),
        "final_checkpoint": str(final_path),
        "history_path": str(history_path),
        "train_seconds": elapsed,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "num_workers": args.num_workers,
        "amp": use_amp,
        "device": str(device),
        "classes": "|".join(CLASS_NAMES),
    }

    del model, optimizer, scheduler, train_ds, val_ds, train_loader, val_loader, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=False)
    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    models_to_train = [normalize_model_name(m) for m in (args.models or ARCHITECTURES)]

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset_dir}")
    print(f"Output : {output_dir}")
    print(f"Models : {models_to_train}")
    print(f"Batch  : {args.batch_size}")
    print(f"Grad accumulation: {args.grad_accum_steps}")
    print_cuda_diagnostics()
    save_json(cuda_diagnostics(), output_dir / "cuda_diagnostics.json")

    dist = dataset_distribution(args.dataset_dir, CLASS_NAMES)
    dist.to_csv(output_dir / "dataset_distribution.csv", index=False)
    print_distribution_and_warnings(dist, CLASS_NAMES, EXPECTED_PER_CLASS_DISTRIBUTION)
    save_labels(CLASS_NAMES, output_dir)

    results = []
    for model_name in models_to_train:
        try:
            results.append(train_one_model(model_name, args, device, output_dir))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print("CUDA out of memory. Coba ulangi dengan --batch-size 8 atau --grad-accum-steps 4.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            raise

    pd.DataFrame(results).to_csv(output_dir / "training_summary.csv", index=False)
    print("Training selesai. Ringkasan tersimpan di:", output_dir / "training_summary.csv")


if __name__ == "__main__":
    main()
