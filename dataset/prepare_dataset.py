"""Jalankan cleaning, split berbasis grup, (opsional) augmentasi, dan audit leakage."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--augment-negative',action='store_true',
        help='Opsional: gandakan train/04 secara offline. Default MATI; ketimpangan ditangani class weight saat training.')
    args=p.parse_args()
    scripts=['clean_raw_dataset.py','split_dataset.py']
    if args.augment_negative:scripts.append('augment_negative_train.py')
    scripts.append('audit_dataset.py')
    for script in scripts:
        print(f'\n>>> {script}',flush=True)
        subprocess.run([sys.executable,str(ROOT/'dataset'/script)],check=True,cwd=ROOT)
    print('\nDataset siap di:',ROOT/'data'/'dataset')

if __name__=='__main__':main()
