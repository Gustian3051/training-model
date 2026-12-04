"""Quantization-aware training (QAT) int8 lalu ekspor ONNX QDQ.

Alur:
  1. Muat checkpoint fp32 terlatih (train/outputs/<arch>/<arch>.pth).
  2. Pasang fake-quantization (torch.ao FX graph mode): bobot per-channel int8 simetris,
     aktivasi uint8 per-tensor. BatchNorm dibekukan (sesuai recipe training awal).
  3. Kalibrasi observer singkat, lalu fine-tune beberapa epoch. Epoch terbaik dipilih dari
     val macro-F1 (TEST TIDAK DIPAKAI).
  4. Ekspor ONNX: bobot konvolusi/linear (sudah dilipat dengan BN) disimpan sebagai int8
     dengan skala hasil QAT; aktivasi memakai pasangan QuantizeLinear/DequantizeLinear.
  5. Evaluasi pada test set dengan prosedur yang sama seperti export_onnx_precisions.py dan
     tambahkan baris `int8_qat` ke train/reports/onnx_precision_comparison.{csv,json}.

Keluaran:
  train/outputs/<arch>/qat/<arch>_qat_state.pt        state QAT terbaik
  train/outputs/<arch>/onnx_precisions/<arch>_int8_qat.onnx
  train/reports/<arch>/qat_history.csv, qat_summary.json, evaluation_onnx_int8_qat/
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import config
from common import (RawPixelModel, class_weights, load_calibration, load_checkpoint, make_loader,
                    save_json, set_seed, sha256, split_files)
from train_model import evaluate, is_better

CLASS_NAMES = list(config.CLASS_MAP.values())


def qat_qconfig():
    from torch.ao.quantization import (FusedMovingAvgObsFakeQuantize, MovingAverageMinMaxObserver,
                                       MovingAveragePerChannelMinMaxObserver, QConfig)
    act = FusedMovingAvgObsFakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255, dtype=torch.quint8,
        qscheme=torch.per_tensor_affine, reduce_range=False)
    # Rentang -127..127 (simetris, seperti kuantisasi bobot ONNX Runtime); skala = maxabs/127.
    wgt = FusedMovingAvgObsFakeQuantize.with_args(
        observer=MovingAveragePerChannelMinMaxObserver, quant_min=-127, quant_max=127, dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric, reduce_range=False, ch_axis=0)
    return QConfig(activation=act, weight=wgt)


def strip_stochastic_depth(module: nn.Module) -> None:
    """Training awal menjalankan backbone dalam mode eval (tanpa stochastic depth); samakan."""
    from torchvision.ops import StochasticDepth
    for name, child in module.named_children():
        if isinstance(child, StochasticDepth):
            setattr(module, name, nn.Identity())
        else:
            strip_stochastic_depth(child)


def prepare_qat(network: nn.Module):
    from torch.ao.quantization import QConfigMapping
    from torch.ao.quantization.quantize_fx import prepare_qat_fx
    import torch.ao.nn.intrinsic.qat as nniqat
    strip_stochastic_depth(network)
    network.train()
    example = (torch.randn(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH),)
    prepared = prepare_qat_fx(network, QConfigMapping().set_global(qat_qconfig()), example_inputs=example)
    prepared.apply(nniqat.freeze_bn_stats)          # BN memakai statistik berjalan, tidak diperbarui
    for m in prepared.modules():                    # parameter BN tetap beku seperti recipe awal
        if isinstance(m, nn.BatchNorm2d):
            for p in m.parameters():
                p.requires_grad = False
    return prepared


def set_mode(prepared, observers: bool, fake_quant: bool) -> None:
    from torch.ao.quantization import disable_fake_quant, disable_observer, enable_fake_quant, enable_observer
    prepared.apply(enable_observer if observers else disable_observer)
    prepared.apply(enable_fake_quant if fake_quant else disable_fake_quant)


@torch.no_grad()
def calibrate_observers(prepared, loader, batches: int) -> None:
    """Isi observer dengan statistik aktivasi (seperti PTQ) sebelum fine-tuning."""
    set_mode(prepared, observers=True, fake_quant=False)
    prepared.eval()
    for i, (images, _) in enumerate(loader):
        prepared(images)
        if i + 1 >= batches:
            break
    set_mode(prepared, observers=True, fake_quant=True)


def eval_frozen(prepared, loader, loss_fn, observers_after: bool):
    """Evaluasi val tanpa mengubah observer (observer tetap aktif di eval bila tidak dimatikan)."""
    set_mode(prepared, observers=False, fake_quant=True)
    result = evaluate(prepared, loader, loss_fn, torch.device('cpu'))
    set_mode(prepared, observers=observers_after, fake_quant=True)
    return result


def train_epoch(prepared, loader, optimizer, loss_fn, max_batches: int | None):
    prepared.train()
    total_loss = correct = total = 0
    for i, (images, labels) in enumerate(loader):
        logits = prepared(images)
        loss = loss_fn(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Loss tidak finit (NaN/inf) selama QAT; hentikan dan periksa batch/skala.')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(labels)
        correct += int((logits.argmax(1) == labels).sum())
        total += len(labels)
        if max_batches and i + 1 >= max_batches:
            break
    return total_loss / total, correct / total


# ---------------------------------------------------------------- ekspor ONNX
class ExportFQ(nn.Module):
    """Fake-quant aktivasi dengan skala beku; diekspor sebagai QuantizeLinear+DequantizeLinear."""
    def __init__(self, fq):
        super().__init__()
        self.scale = float(fq.scale.detach().reshape(-1)[0])
        self.zero_point = int(fq.zero_point.detach().reshape(-1)[0])
        self.qmin, self.qmax = int(fq.quant_min), int(fq.quant_max)

    def forward(self, x):
        return torch.fake_quantize_per_tensor_affine(x, self.scale, self.zero_point, self.qmin, self.qmax)


def _set_module(root: nn.Module, dotted: str, new: nn.Module) -> None:
    parts = dotted.split('.')
    parent = root.get_submodule('.'.join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], new)


@torch.no_grad()
def to_export_module(prepared):
    """Ganti modul QAT dengan Conv/Linear biasa berbobot sudah di-grid int8 dan fake-quant aktivasi beku.

    Mengembalikan (module, records) dengan records = [(bobot float32 pada grid, skala per-channel)].
    """
    import torch.ao.nn.intrinsic.qat as nniqat
    import torch.ao.nn.qat as nnqat
    from torch.ao.quantization.fake_quantize import FakeQuantizeBase
    set_mode(prepared, observers=False, fake_quant=True)
    prepared.eval()
    records = []
    # FX menaruh fake-quant aktivasi di tingkat atas; iterasi langsung agar objek bersama tidak terlewat.
    for name in [n for n, m in prepared._modules.items()
                 if n.startswith('activation_post_process') and isinstance(m, FakeQuantizeBase)]:
        setattr(prepared, name, ExportFQ(prepared._modules[name]))
    for name, mod in list(prepared.named_modules()):
        qat_conv = isinstance(mod, (nniqat.ConvBn2d, nniqat.ConvBnReLU2d, nniqat.ConvReLU2d, nnqat.Conv2d))
        qat_linear = isinstance(mod, (nnqat.Linear, nniqat.LinearReLU))
        if not (qat_conv or qat_linear):
            continue
        relu = 'ReLU' in type(mod).__name__
        weight = mod.weight.detach().clone()
        bias = None if mod.bias is None else mod.bias.detach().clone()
        if hasattr(mod, 'bn'):                      # lipat BN ke bobot, persis jalur approximate QAT
            bn = mod.bn
            s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
            weight = weight * s.reshape(-1, 1, 1, 1)
            b0 = torch.zeros_like(bn.running_mean) if bias is None else bias
            bias = bn.bias.detach() + (b0 - bn.running_mean) * s
        wq = mod.weight_fake_quant(weight)
        scale = mod.weight_fake_quant.scale.detach().clone().reshape(-1)
        wzp = mod.weight_fake_quant.zero_point.detach().clone().reshape(-1).to(torch.int32)
        if qat_conv:
            new = nn.Conv2d(mod.in_channels, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                            mod.dilation, mod.groups, bias=True)
        else:
            new = nn.Linear(mod.in_features, mod.out_features, bias=bias is not None)
        new.weight.copy_(wq)
        if bias is not None:
            new.bias.copy_(bias)
        else:
            nn.init.zeros_(new.bias) if new.bias is not None else None
        records.append((wq.numpy().astype(np.float32).copy(), scale.numpy().astype(np.float32).copy(),
                        wzp.numpy().astype(np.int32).copy()))
        _set_module(prepared, name, nn.Sequential(new, nn.ReLU()) if relu else new)
    return prepared, records


def export_qat_onnx(prepared, output: Path):
    """Ekspor ke ONNX lalu simpan bobot Conv/Gemm sebagai int8 + DequantizeLinear per-channel."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    module, records = to_export_module(prepared)
    wrapper = RawPixelModel(module).eval()
    sample = torch.rand(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH) * 255
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, sample, str(output), opset_version=17, input_names=['image'],
                      output_names=['probabilities'], export_params=True, do_constant_folding=True, dynamo=False)
    model = onnx.load(str(output))
    graph = model.graph
    by_bytes = {w.tobytes(): (w, sc, zp) for w, sc, zp in records}
    inits = {i.name: i for i in graph.initializer}
    new_nodes, drop, converted, missing = [], set(), 0, []
    resym = 0
    for node in graph.node:
        if node.op_type not in ('Conv', 'Gemm'):
            continue
        name = node.input[1]
        init = inits.get(name)
        if init is None:
            missing.append(node.name)
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        hit = by_bytes.get(arr.tobytes())
        if hit is None:
            missing.append(node.name)
            continue
        _, scale, zero = hit
        scale, zero = scale.copy(), zero.copy()
        shape = (-1,) + (1,) * (arr.ndim - 1)
        # Observer PyTorch dapat memberi zero-point != 0 pada sebagian kanal, tetapi kernel int8
        # ONNX Runtime (QLinearConv) mensyaratkan zero-point bobot seragam. Kuantisasi ulang kanal
        # tersebut ke grid simetris (zero-point 0, skala = maks|w|/127).
        for c in np.flatnonzero(zero != 0):
            m = float(np.abs(arr[c]).max())
            if m > 0:
                scale[c] = m / 127.0
            zero[c] = 0
        resym += int(np.count_nonzero(hit[2]))
        q = np.clip(np.round(arr / np.maximum(scale.reshape(shape), 1e-30)), -127, 127).astype(np.int8)
        wq_name, sc_name, zp_name = name + '_q', name + '_scale', name + '_zp'
        graph.initializer.extend([numpy_helper.from_array(q, wq_name),
                                  numpy_helper.from_array(scale.astype(np.float32), sc_name),
                                  numpy_helper.from_array(zero.astype(np.int8), zp_name)])
        new_nodes.append(helper.make_node('DequantizeLinear', [wq_name, sc_name, zp_name], [name],
                                          axis=0, name=name + '_dq'))
        drop.add(name)
        converted += 1
    kept = [i for i in graph.initializer if i.name not in drop]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    old = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + old)
    onnx.checker.check_model(model)
    onnx.save(model, str(output))
    return {'weights_int8': converted, 'unmatched_nodes': missing, 'channels_requantized_symmetric': resym}


def main():
    config.select_arch()
    p = argparse.ArgumentParser(description='QAT int8 + ekspor ONNX QDQ + evaluasi test.')
    p.add_argument('--arch', choices=list(config.ARCHITECTURES), default=config.ARCH)
    p.add_argument('--dataset', type=Path, default=config.DATASET_DIR)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--observer-epochs', type=int, default=3, help='Epoch pertama observer aktif; sesudahnya skala dibekukan')
    p.add_argument('--calibration-batches', type=int, default=20)
    p.add_argument('--max-train-batches', type=int, default=None, help='Hanya untuk uji cepat')
    p.add_argument('--skip-eval', action='store_true', help='Lewati evaluasi test (uji cepat)')
    p.add_argument('--export-only', action='store_true', help='Tanpa training: muat state QAT tersimpan lalu ekspor + evaluasi')
    p.add_argument('--threads', type=int, default=config.TFLITE_NUM_THREADS)
    args = p.parse_args()
    set_seed()
    dataset = args.dataset.resolve()
    train_loader = make_loader(dataset, 'train', args.batch_size, 0, balance=config.IMBALANCE_MODE)
    val_loader = make_loader(dataset, 'val', args.batch_size, 0)
    weights = class_weights(train_loader.dataset.targets) if config.IMBALANCE_MODE == 'weights' else None
    train_loss = nn.CrossEntropyLoss(weight=weights)
    val_loss = nn.CrossEntropyLoss()

    network, _ = load_checkpoint(config.CHECKPOINT.resolve())
    fp32_val = evaluate(network, val_loader, val_loss, torch.device('cpu'))
    print(f"fp32 val: acc={fp32_val['accuracy']:.4f} macroF1={fp32_val['macro_f1']:.4f}", flush=True)
    prepared = prepare_qat(network)
    saved = config.MODELS_DIR / 'qat' / f'{config.ARCH}_qat_state.pt'
    if args.export_only:
        prior = json.loads((config.REPORTS_DIR / 'qat_summary.json').read_text(encoding='utf-8'))
        prepared.load_state_dict(torch.load(saved))
        start = eval_frozen(prepared, val_loader, val_loss, observers_after=False)
        args.epochs = 0
    else:
        calibrate_observers(prepared, train_loader, args.calibration_batches)
        start = eval_frozen(prepared, val_loader, val_loss, observers_after=True)
    print(f"QAT awal (setelah kalibrasi, sebelum training): val acc={start['accuracy']:.4f} macroF1={start['macro_f1']:.4f}", flush=True)

    params = [q for q in prepared.parameters() if q.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr / 10)
    best = {'loss': float('inf'), 'macro_f1': -1.0, 'accuracy': None, 'recalls': None, 'epoch': 0, 'state': None}
    history = [dict(epoch=0, train_loss='', train_accuracy='', val_loss=start['loss'],
                    val_accuracy=start['accuracy'], val_macro_f1=start['macro_f1'], learning_rate='')]
    if is_better(start, best):
        best.update(loss=start['loss'], macro_f1=start['macro_f1'], accuracy=start['accuracy'], recalls=start['recalls'],
                    epoch=0, state={k: v.detach().cpu().clone() for k, v in prepared.state_dict().items()})
    for epoch in range(1, args.epochs + 1):
        if epoch == args.observer_epochs + 1:
            set_mode(prepared, observers=False, fake_quant=True)     # bekukan skala aktivasi/bobot
        t0 = time.time()
        tl, ta = train_epoch(prepared, train_loader, optimizer, train_loss, args.max_train_batches)
        scheduler.step()
        val = eval_frozen(prepared, val_loader, val_loss, observers_after=epoch < args.observer_epochs)
        history.append(dict(epoch=epoch, train_loss=tl, train_accuracy=ta, val_loss=val['loss'], val_accuracy=val['accuracy'],
                            val_macro_f1=val['macro_f1'], learning_rate=optimizer.param_groups[0]['lr']))
        print(f"QAT epoch={epoch:02d} train_loss={tl:.4f} train_acc={ta:.4f} val_loss={val['loss']:.4f} "
              f"val_acc={val['accuracy']:.4f} val_macroF1={val['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if is_better(val, best):
            best.update(loss=val['loss'], macro_f1=val['macro_f1'], accuracy=val['accuracy'], recalls=val['recalls'],
                        epoch=epoch, state={k: v.detach().cpu().clone() for k, v in prepared.state_dict().items()})
    if args.export_only:
        best['epoch'] = prior['selected_epoch']
    else:
        prepared.load_state_dict(best['state'])
    final_val = eval_frozen(prepared, val_loader, val_loss, observers_after=False)
    print(f"QAT terpilih: epoch={best['epoch']} val acc={final_val['accuracy']:.4f} macroF1={final_val['macro_f1']:.4f}", flush=True)

    if not args.export_only:
        qat_dir = config.MODELS_DIR / 'qat'
        qat_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best['state'], qat_dir / f'{config.ARCH}_qat_state.pt')
        with (config.REPORTS_DIR / 'qat_history.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

    onnx_path = config.MODELS_DIR / 'onnx_precisions' / f'{config.ARCH}_int8_qat.onnx'
    # Simpan nilai referensi PyTorch fake-quant sebelum modul diganti untuk ekspor.
    ref_images = [torch.from_numpy(__import__('common').image_raw_nchw(p)) for p in split_files(dataset, 'val')[0][::6][:100]]
    ref_net = RawPixelModel(prepared).eval()
    ref_val_y = np.array(split_files(dataset, 'val')[1][::6][:100])
    with torch.no_grad():
        ref = torch.cat([ref_net(x) for x in ref_images]).numpy()
    info = export_qat_onnx(prepared, onnx_path)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    got = np.concatenate([sess.run(None, {'image': x.numpy()})[0] for x in ref_images])
    info['max_prob_diff_vs_pytorch_fakequant'] = float(np.max(np.abs(ref - got)))
    info['argmax_agreement_vs_pytorch_fakequant'] = float(np.mean(ref.argmax(1) == got.argmax(1)))
    info['val100_acc_pytorch_fakequant'] = float(np.mean(ref.argmax(1) == ref_val_y))
    info['val100_acc_onnx'] = float(np.mean(got.argmax(1) == ref_val_y))
    print('Ekspor ONNX:', info, flush=True)

    summary = {'architecture': config.ARCH, 'epochs_requested': args.epochs, 'selected_epoch': best['epoch'],
               'lr': args.lr, 'export_fix': 'zero-point bobot per kanal dibawa ke ONNX' if args.export_only else None, 'observer_epochs': args.observer_epochs, 'calibration_batches': args.calibration_batches,
               'val_fp32': {'accuracy': fp32_val['accuracy'], 'macro_f1': fp32_val['macro_f1']},
               'val_qat_start': ({'accuracy': prior['val_qat_start']['accuracy'], 'macro_f1': prior['val_qat_start']['macro_f1']}
                                 if args.export_only else {'accuracy': start['accuracy'], 'macro_f1': start['macro_f1']}),
               'val_qat_selected': {'accuracy': final_val['accuracy'], 'macro_f1': final_val['macro_f1']},
               'export': info, 'onnx': str(onnx_path), 'onnx_sha256': sha256(onnx_path), 'torch': torch.__version__,
               'test_split_used_for_training_or_selection': False}
    save_json(config.REPORTS_DIR / 'qat_summary.json', summary)
    if args.skip_eval:
        return

    from export_onnx_precisions import evaluate as eval_onnx
    test_paths, y_true = split_files(dataset, 'test')
    calibration = load_calibration(config.CHECKPOINT.resolve())
    result, probs = eval_onnx(onnx_path, test_paths, y_true, calibration, config.REPORTS_DIR / 'evaluation_onnx_int8_qat',
                              'onnx_int8_qat', args.threads)
    base = json.loads((config.REPORTS_DIR / 'evaluation_onnx_fp32' / 'onnx_fp32_metrics.json').read_text(encoding='utf-8'))
    base_pred = np.asarray(__import__('pandas').read_csv(config.REPORTS_DIR / 'evaluation_onnx_fp32' / 'onnx_fp32_predictions.csv')['pred_index'])
    row = {'arch': config.ARCH, 'precision': 'int8_qat', 'file': str(onnx_path), 'sha256': sha256(onnx_path),
           'size_mb': result['file_size_mb'], 'accuracy': result['accuracy'], 'macro_f1': result['macro_f1'],
           'accuracy_ci95_low': result['accuracy_ci95_low'], 'accuracy_ci95_high': result['accuracy_ci95_high'],
           'negative_false_positive_rate': result['negative_false_positive_rate'],
           'pest_missed_as_negative_rate': result['pest_missed_as_negative_rate'],
           'latency_ms_median': result['latency_ms_median'], 'latency_ms_p95': result['latency_ms_p95'],
           'argmax_agreement_vs_fp32': float(np.mean(base_pred == probs.argmax(1))),
           'max_prob_diff_vs_fp32': None, 'calibration_images': None,
           'int8_fp32_layers': None, 'int8_selection': {'method': 'QAT', 'selected_epoch': best['epoch'],
                                                       'val_acc_qat': final_val['accuracy'], 'val_acc_fp32': fp32_val['accuracy']}}
    reports = config.TRAIN_DIR / 'reports'
    path = reports / 'onnx_precision_comparison.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
    rows = [r for r in rows if not (r['arch'] == config.ARCH and r['precision'] == 'int8_qat')] + [row]
    path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    __import__('pandas').DataFrame(rows).to_csv(reports / 'onnx_precision_comparison.csv', index=False)
    print(f"TEST int8_qat: akurasi={result['accuracy']:.4f} macroF1={result['macro_f1']:.4f} "
          f"ukuran={result['file_size_mb']} MB median={result['latency_ms_median']:.2f} ms "
          f"(fp32 acc={base['accuracy']:.4f})")


if __name__ == '__main__':
    main()
