"""Ringkas metrik dari hasil evaluasi, tanpa mengarang hasil.

Tanpa --arch-compare: ringkas ketiga format (pth/onnx/tflite) untuk SATU arsitektur (--arch).
Dengan --arch-compare: bandingkan arsitektur pada test set yang sama (format dipilih --format).
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config

COLUMNS=['accuracy','accuracy_ci95_low','accuracy_ci95_high','macro_f1','macro_f1_ci95_low','macro_f1_ci95_high',
         'recall_penggerek_batang','recall_wereng_batang_cokelat','recall_walang_sangit','recall_bukan_hama',
         'negative_false_positive_rate','pest_missed_as_negative_rate','ece_uncalibrated',
         'file_size_mb','latency_ms_median']


def compare_formats():
    rows=[]
    for fmt in ('pth','onnx','tflite'):
        path=config.REPORTS_DIR/f'evaluation_{fmt}'/f'{fmt}_metrics.json'
        if not path.exists():raise FileNotFoundError(f'Jalankan evaluasi {fmt}: {path}')
        rows.append(dict(format=fmt,**json.loads(path.read_text(encoding='utf-8'))))
    output=config.REPORTS_DIR/'model_comparison.csv'
    pd.DataFrame(rows).to_csv(output,index=False)
    print(pd.DataFrame(rows)[['format','accuracy','macro_precision','macro_recall','macro_f1','file_size_mb']].to_string(index=False))
    print('Perbandingan:',output)


def compare_architectures(fmt:str):
    from common import build_model
    rows=[]
    for arch in config.ARCHITECTURES:
        path=config.TRAIN_DIR/'reports'/arch/f'evaluation_{fmt}'/f'{fmt}_metrics.json'
        if not path.exists():
            print(f'[lewati] {arch}: belum ada {path}');continue
        m=json.loads(path.read_text(encoding='utf-8'))
        params=sum(p.numel() for p in build_model(pretrained=False,arch=arch).parameters())
        rows.append(dict(arch=arch,format=fmt,parameters=params,**{c:m.get(c) for c in COLUMNS}))
    if not rows:raise FileNotFoundError('Belum ada hasil evaluasi arsitektur mana pun')
    df=pd.DataFrame(rows)
    output=config.TRAIN_DIR/'reports'/'architecture_comparison.csv'
    df.to_csv(output,index=False)
    show=['arch','parameters','accuracy','macro_f1','negative_false_positive_rate','pest_missed_as_negative_rate','file_size_mb','latency_ms_median']
    print(df[show].to_string(index=False))
    print('Catatan: bandingkan dengan interval kepercayaan (*_ci95_*); selisih kecil pada test set kecil tidak bermakna.')
    print('Perbandingan:',output)


def main():
    config.select_arch()
    p=argparse.ArgumentParser()
    p.add_argument('--arch',choices=list(config.ARCHITECTURES),default=config.ARCH)
    p.add_argument('--arch-compare',action='store_true',help='Bandingkan semua arsitektur yang sudah dievaluasi')
    p.add_argument('--format',choices=['pth','onnx','tflite'],default='pth',help='Format untuk --arch-compare')
    args=p.parse_args()
    compare_architectures(args.format) if args.arch_compare else compare_formats()

if __name__=='__main__':main()
