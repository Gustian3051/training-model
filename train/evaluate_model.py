"""Evaluasi model pada test set (tidak dipakai untuk training atau tuning)."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import config
from common import (RawPixelModel, calculate_metrics, image_raw_nchw, load_calibration, load_checkpoint,
                    make_ort_session, split_files)


def get_tflite_interpreter():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
        return Interpreter


def main():
    config.select_arch()
    p=argparse.ArgumentParser()
    p.add_argument('--arch',choices=list(config.ARCHITECTURES),default=config.ARCH)
    p.add_argument('--dataset',type=Path,default=config.DATASET_DIR)
    p.add_argument('--format',choices=['all','pth','onnx','tflite'],default='all')
    p.add_argument('--checkpoint',type=Path,default=config.CHECKPOINT)
    p.add_argument('--onnx',type=Path,default=config.ONNX_MODEL)
    p.add_argument('--tflite',type=Path,default=config.TFLITE_MODEL)
    p.add_argument('--provider',choices=['cpu','cuda','auto'],default='cpu',
        help='Perangkat ONNX Runtime untuk format onnx (default cpu agar sebanding dengan laporan sebelumnya). cuda butuh onnxruntime-gpu.')
    p.add_argument('--min-agreement',type=float,default=config.MIN_PARITY_AGREEMENT,
        help='Kesepakatan argmax minimum antar format; di bawahnya proses GAGAL (exit non-zero)')
    args=p.parse_args()
    paths,y_true=split_files(args.dataset.resolve(),'test')
    calibration=load_calibration(args.checkpoint.resolve()) if args.checkpoint.is_file() else None
    if calibration is None:print('PERINGATAN: calibration.json tidak ada; metrik ambang/kalibrasi dilewati (jalankan train/calibrate.py).')
    elif calibration.get('confidence_threshold') is None:print('PERINGATAN: kalibrasi tidak menemukan ambang yang memenuhi target; metrik ambang dilewati.')
    formats=['pth','onnx','tflite'] if args.format=='all' else [args.format]
    if 'pth' in formats:
        network,_=load_checkpoint(args.checkpoint.resolve())
        model=RawPixelModel(network).eval()
    if 'onnx' in formats:
        sess,onnx_device=make_ort_session(args.onnx.resolve(),args.provider)
        print('ONNX Runtime berjalan di:',onnx_device)
    if 'tflite' in formats:
        interpreter=get_tflite_interpreter()(model_path=str(args.tflite.resolve()),num_threads=config.TFLITE_NUM_THREADS)
        interpreter.allocate_tensors()
        inp=interpreter.get_input_details()[0]
        shape=inp['shape'].tolist()
        if shape==[1,224,224,3]:layout='NHWC'
        elif shape==[1,3,224,224]:layout='NCHW'
        else:raise ValueError('Shape input TFLite tidak didukung: '+str(shape))
        if inp['dtype']!=np.float32:raise ValueError('Diharapkan input TFLite float32')
        out=interpreter.get_output_details()[0]
        # Tolak model TFLite dengan output bukan 4 kelas.
        if out['shape'].tolist() != [1,len(config.CLASS_MAP)]:
            raise ValueError('Output TFLite tidak sesuai 4 kelas')
    results={}
    for fmt in formats:
        probs=[];latencies=[]
        if fmt=='onnx' and onnx_device!='CPU':   # pemanasan GPU agar latensi tidak memuat inisialisasi awal
            for _ in range(3):sess.run(None,{'image':image_raw_nchw(paths[0])})
        for index,path in enumerate(paths,1):
            raw=image_raw_nchw(path)
            if fmt=='pth':
                with torch.no_grad():
                    t0=time.perf_counter()
                    prediction=model(torch.from_numpy(raw)).numpy()
            elif fmt=='onnx':
                t0=time.perf_counter()
                prediction=sess.run(None,{'image':raw})[0]
            else:
                x=raw.transpose(0,2,3,1) if layout=='NHWC' else raw
                interpreter.set_tensor(inp['index'],x)
                t0=time.perf_counter()
                interpreter.invoke()
                prediction=interpreter.get_tensor(out['index'])
            latencies.append((time.perf_counter()-t0)*1000)
            probs.append(prediction[0])
            if index%50==0 or index==len(paths):print(f'{fmt}: {index}/{len(paths)}')
        probabilities=np.stack(probs)
        model_path={'pth':args.checkpoint,'onnx':args.onnx,'tflite':args.tflite}[fmt].resolve()
        extra={'file_size_mb':round(model_path.stat().st_size/1048576,3),
            'latency_ms_mean':float(np.mean(latencies)),
            'latency_ms_median':float(np.median(latencies)),
            'latency_ms_p95':float(np.percentile(latencies,95)),
            'latency_device':onnx_device if fmt=='onnx' else 'CPU','latency_excludes_preprocessing':True}
        result=calculate_metrics(y_true,probabilities,paths,config.REPORTS_DIR/f'evaluation_{fmt}',fmt,extra,calibration)
        print(fmt,'accuracy=',result['accuracy'],'macro F1=',result['macro_f1'],
              '| FPR bukan_hama=',result['negative_false_positive_rate'],
              '| hama terlewat=',result['pest_missed_as_negative_rate'])
        results[fmt]=result
    # Hanya hasil empiris; tidak pernah membuat angka metrik fiktif.
    if len(formats)>1:
        import pandas as pd
        pd.DataFrame([dict(model=k,**v) for k,v in results.items()]).to_csv(config.REPORTS_DIR/'model_comparison.csv',index=False)
        preds={fmt:pd.read_csv(config.REPORTS_DIR/f'evaluation_{fmt}'/f'{fmt}_predictions.csv') for fmt in formats}
        base=preds[formats[0]]
        parity={}
        for fmt in formats[1:]:
            other=preds[fmt]
            if base['filepath'].tolist()!=other['filepath'].tolist():raise RuntimeError('Urutan test images tidak identik')
            parity[fmt]={'against':formats[0],'argmax_agreement':float(np.mean(base['pred_index'].to_numpy()==other['pred_index'].to_numpy()))}
        (config.REPORTS_DIR/'prediction_parity.json').write_text(json.dumps(parity,indent=2),encoding='utf-8')
        bad={f:v['argmax_agreement'] for f,v in parity.items() if v['argmax_agreement']<args.min_agreement}
        if bad:
            raise SystemExit(f'PARITY GAGAL: kesepakatan argmax di bawah {args.min_agreement}: {bad}. Jangan deploy.')
    print('Laporan evaluasi:',config.REPORTS_DIR)

if __name__=='__main__':main()
