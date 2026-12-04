"""Health-check lingkungan dan dependensi konversi opsional."""
from __future__ import annotations
import importlib
import platform
import sys
import torch
import torchvision

def main():
    print('Python:',sys.version)
    print('OS:',platform.platform())
    print('PyTorch:',torch.__version__,'TorchVision:',torchvision.__version__)
    print('CUDA (PyTorch):',torch.cuda.is_available(),'| build CUDA:',torch.version.cuda)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p=torch.cuda.get_device_properties(i)
            print(f'  GPU {i}:',p.name,f'({p.total_memory/2**30:.1f} GB)')
    else:
        print('  Training akan memakai CPU. Untuk GPU NVIDIA lihat README, bagian GPU NVIDIA.')
    failed=[]
    for name in ('onnx','onnxruntime','onnx2tf','ai_edge_litert.interpreter'):
        try:
            mod=importlib.import_module(name)
            print(name,':',getattr(mod,'__version__','installed'))
        except (ImportError,RuntimeError) as exc:
            failed.append(name)
            print(name,': belum tersedia / gagal load (',str(exc)[:120],')')
            if 'DLL load failed' in str(exc):
                print('  >> Windows: pasang Microsoft Visual C++ Redistributable x64 terbaru (14.40+):')
                print('     winget install --id Microsoft.VCRedist.2015+.x64 -e')
                print('     atau https://aka.ms/vs/17/release/vc_redist.x64.exe, lalu jalankan ulang.')
    try:
        import onnxruntime as ort
        av=ort.get_available_providers()
        print('ONNX Runtime providers:',av)
        if 'CUDAExecutionProvider' not in av:print('  Inferensi ONNX hanya CPU (onnxruntime-gpu belum terpasang).')
    except ImportError:pass
    x=torch.rand(1,3,224,224)
    print('Dummy tensor:',list(x.shape),'PASS')
    if failed:
        # Gagal di sini (detik) lebih baik daripada gagal di konversi TFLite setelah training berpuluh menit.
        print('GAGAL: dependensi ekspor tidak bisa dimuat:',', '.join(failed))
        sys.exit(1)

if __name__=='__main__':main()
