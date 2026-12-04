"""ONNX -> TFLite FP32 dengan onnx2tf; validasi bentuk dan parity opsional."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import config
from common import image_raw_nchw, save_json, sha256, split_files


def interpreter_type():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        try:
            from tensorflow.lite import Interpreter
            return Interpreter
        except ImportError as exc:
            raise RuntimeError('Butuh ai-edge-litert (pip install -r requirements.txt) untuk memvalidasi TFLite') from exc


def main():
    config.select_arch()
    parser=argparse.ArgumentParser()
    parser.add_argument('--arch',choices=list(config.ARCHITECTURES),default=config.ARCH)
    parser.add_argument('--onnx',type=Path,default=config.ONNX_MODEL)
    parser.add_argument('--output',type=Path,default=config.TFLITE_MODEL)
    parser.add_argument('--parity-tolerance',type=float,default=0.02)
    parser.add_argument('--dataset',type=Path,default=config.DATASET_DIR,help='Sumber gambar val untuk uji parity nyata')
    parser.add_argument('--parity-images',type=int,default=config.PARITY_REAL_IMAGES)
    parser.add_argument('--min-agreement',type=float,default=config.MIN_PARITY_AGREEMENT)
    args=parser.parse_args()
    source=args.onnx.resolve()
    if not source.is_file():raise FileNotFoundError('ONNX belum ada, jalankan export_onnx.py: '+str(source))
    import json
    previous=config.REPORTS_DIR/'onnx_export.json'
    if previous.is_file():
        info=json.loads(previous.read_text(encoding='utf-8'))
        if info.get('sha256') != sha256(source):
            raise RuntimeError('ONNX telah berubah dari hasil ekspor sebelumnya; ekspor ulang atau periksa provenance')
    # Jangan meninggalkan TFLite lama jika konversi checkpoint baru gagal.
    args.output.unlink(missing_ok=True)
    (config.REPORTS_DIR/'tflite_export.json').unlink(missing_ok=True)
    import onnxruntime as ort
    import onnx2tf
    # onnx2tf Python API berubah antar versi; gunakan CLI sebagai antarmuka stabil.
    with tempfile.TemporaryDirectory(prefix='onnx2tf_') as folder:
        subprocess.run([sys.executable,'-m','onnx2tf.onnx2tf','-i',str(source),'-o',folder,'-b','1'],check=True)
        candidates=list(Path(folder).rglob('*_float32.tflite'))
        if not candidates:
            candidates=[p for p in Path(folder).rglob('*.tflite') if 'float16' not in p.name.lower() and 'int8' not in p.name.lower()]
        if len(candidates)!=1:
            raise RuntimeError(f'Tidak ditemukan tepat satu model TFLite FP32. Ditemukan: {candidates}')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(candidates[0],args.output)
    Interpreter=interpreter_type()
    tflite=Interpreter(model_path=str(args.output),num_threads=config.TFLITE_NUM_THREADS)
    input_info=tflite.get_input_details()[0]
    shape=input_info['shape'].tolist()
    if shape[0]!=1:
        tflite.resize_tensor_input(input_info['index'],[1,*shape[1:]],strict=False)
    tflite.allocate_tensors()
    input_info=tflite.get_input_details()[0];output_info=tflite.get_output_details()[0]
    shape=input_info['shape'].tolist()
    if shape==[1,224,224,3]:layout='NHWC'
    elif shape==[1,3,224,224]:layout='NCHW'
    else:raise RuntimeError(f'Shape TFLite di luar kontrak: {shape}')
    if input_info['dtype']!=np.float32:
        raise RuntimeError(f'Input TFLite harus float32: {input_info["dtype"]}')
    rng=np.random.default_rng(42)
    raw=rng.uniform(0,255,(1,3,224,224)).astype('float32')
    x=raw.transpose(0,2,3,1) if layout=='NHWC' else raw
    tflite.set_tensor(input_info['index'],x)
    tflite.invoke()
    result=tflite.get_tensor(output_info['index'])
    session=ort.InferenceSession(str(source),providers=['CPUExecutionProvider'])
    expected=session.run(None,{'image':raw})[0]
    diff=float(np.max(np.abs(result-expected))) if result.shape==expected.shape else float('inf')
    if result.shape!=(1,len(config.CLASS_MAP)) or not np.isfinite(diff) or diff>args.parity_tolerance:
        args.output.unlink(missing_ok=True)
        raise RuntimeError(f'Parity ONNX -> TFLite gagal: shape={result.shape}, max abs diff={diff:.6f}; jangan deploy')
    # Parity pada GAMBAR NYATA (split val, bukan test): input acak tidak mewakili distribusi foto.
    val_paths,_=split_files(args.dataset.resolve(),'val')
    chosen=sorted(rng.choice(len(val_paths),size=min(args.parity_images,len(val_paths)),replace=False).tolist())
    agree=[];real_diffs=[]
    for i in chosen:
        raw_i=image_raw_nchw(val_paths[i])
        tflite.set_tensor(input_info['index'],raw_i.transpose(0,2,3,1) if layout=='NHWC' else raw_i)
        tflite.invoke()
        got=tflite.get_tensor(output_info['index'])
        want=session.run(None,{'image':raw_i})[0]
        agree.append(int(got.argmax())==int(want.argmax()))
        real_diffs.append(float(np.max(np.abs(got-want))))
    agreement=float(np.mean(agree));real_max=float(np.max(real_diffs))
    if agreement<args.min_agreement or real_max>args.parity_tolerance:
        args.output.unlink(missing_ok=True)
        raise RuntimeError(f'Parity ONNX -> TFLite pada {len(chosen)} gambar val gagal: argmax agreement={agreement:.4f} '
                           f'(min {args.min_agreement}), max abs diff={real_max:.6f} (toleransi {args.parity_tolerance}); jangan deploy')
    save_json(config.REPORTS_DIR/'tflite_export.json',{
        'source_onnx':str(source),'tflite':str(args.output.resolve()),
        'input_shape':shape,'input_dtype':str(input_info['dtype']),'layout':layout,
        'output_shape':result.shape,'size_bytes':args.output.stat().st_size,
        'sha256':sha256(args.output),'max_abs_difference':diff,
        'test':'random RGB input 0..255; compare ONNX',
        'parity_tolerance':args.parity_tolerance,
        'real_image_parity':{'split':'val','images':len(chosen),'argmax_agreement':agreement,
            'max_abs_difference':real_max,'min_agreement_required':args.min_agreement},
    })
    print('TFLite FP32 berhasil, layout=',layout,'max_abs_diff=',diff,'path=',args.output)


if __name__=='__main__':main()
