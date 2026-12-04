"""Ekspor .pth menjadi ONNX berisi preprocessing dan softmax."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import config
from common import RawPixelModel, load_checkpoint, save_json, sha256


def main():
    config.select_arch()
    parser=argparse.ArgumentParser()
    parser.add_argument('--arch',choices=list(config.ARCHITECTURES),default=config.ARCH)
    parser.add_argument('--checkpoint',type=Path,default=config.CHECKPOINT)
    parser.add_argument('--output',type=Path,default=config.ONNX_MODEL)
    args=parser.parse_args()
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit('Install dependensi ekspor: pip install -r requirements-export.txt') from exc
    model,_=load_checkpoint(args.checkpoint.resolve())
    exported=RawPixelModel(model).eval()
    sample=torch.rand(1,3,config.IMAGE_HEIGHT,config.IMAGE_WIDTH,dtype=torch.float32)*255
    args.output.parent.mkdir(parents=True,exist_ok=True)
    config.TFLITE_MODEL.unlink(missing_ok=True)
    (config.REPORTS_DIR/'tflite_export.json').unlink(missing_ok=True)
    torch.onnx.export(exported,sample,str(args.output),opset_version=17,
        input_names=['image'],output_names=['probabilities'],export_params=True,
        do_constant_folding=True,dynamo=False)
    onnx.checker.check_model(str(args.output))
    session=ort.InferenceSession(str(args.output),providers=['CPUExecutionProvider'])
    actual=session.run(None,{'image':sample.numpy()})[0]
    with torch.no_grad():expected=exported(sample).numpy()
    max_diff=float(np.max(np.abs(expected-actual)))
    if actual.shape!=(1,len(config.CLASS_MAP)) or max_diff>1e-4:
        args.output.unlink(missing_ok=True)
        raise RuntimeError(f'Parity PyTorch -> ONNX gagal, max_diff={max_diff:.6g}')
    save_json(config.REPORTS_DIR/'onnx_export.json',{'source':str(args.checkpoint.resolve()),
        'onnx':str(args.output.resolve()),'size_bytes':args.output.stat().st_size,
        'sha256':sha256(args.output),'source_checkpoint_sha256':sha256(args.checkpoint.resolve()),'max_abs_difference':max_diff,
        'input':'float32 NCHW [1,3,224,224], RGB 0..255','output':'float32 [1,4] probabilities',
        'includes_normalization':True})
    print('ONNX berhasil dan parity PASS:',args.output)


if __name__=='__main__':main()
