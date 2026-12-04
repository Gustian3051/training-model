"""Jalankan pipeline berurutan dan hentikan saat satu langkah gagal."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import config


def run(script: str, *args: str):
    print(f'\n>>> {script} {" ".join(args)}',flush=True)
    subprocess.run([sys.executable,str(ROOT/script),*args],check=True,cwd=ROOT)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arch',choices=[*config.ARCHITECTURES,'all'],default=config.DEFAULT_ARCH,
        help="Arsitektur; 'all' melatih semua arsitektur di config.ARCHITECTURES pada dataset & split yang sama lalu membandingkan")
    p.add_argument('--skip-prepare',action='store_true',help='Gunakan data/dataset existing')
    p.add_argument('--stage1-epochs',type=int)
    p.add_argument('--stage2-epochs',type=int)
    p.add_argument('--no-pretrained',action='store_true')
    p.add_argument('--imbalance',choices=['weights','sampler','none'])
    p.add_argument('--augment-negative',action='store_true',help='Augmentasi offline train/04 (default mati)')
    args=p.parse_args()
    if not args.skip_prepare:run('dataset/prepare_dataset.py',*(['--augment-negative'] if args.augment_negative else []))
    train_args=[]
    if args.imbalance:train_args+=['--imbalance',args.imbalance]
    if args.stage1_epochs is not None:train_args+=['--stage1-epochs',str(args.stage1_epochs)]
    if args.stage2_epochs is not None:train_args+=['--stage2-epochs',str(args.stage2_epochs)]
    if args.no_pretrained:train_args+=['--no-pretrained']
    archs=list(config.ARCHITECTURES) if args.arch=='all' else [args.arch]
    for arch in archs:
        a=['--arch',arch]
        print(f'\n===== {config.ARCHITECTURES[arch]} ({arch}) =====')
        run('train/train_model.py',*a,*train_args)
        run('train/calibrate.py',*a)
        run('train/export_onnx.py',*a)
        run('train/convert_tflite.py',*a)
        run('train/evaluate_model.py',*a)
        run('train/compare_results.py',*a)
    if len(archs)>1:run('train/compare_results.py','--arch-compare','--format','tflite')
    print('\nSELESAI: model .pth / .onnx / .tflite serta laporan telah dibuat di train/outputs/<arch>/ dan train/reports/<arch>/.')

if __name__=='__main__':main()
