"""Launch the portable width-512 starter on a real CUDA/ROCm/XPU device; never fall back to CPU.
First execution stops after two optimizer steps and saves run/last.pt for inspection.
Re-run with --continue-run for an exact resume on the same backend.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from .common import read_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kit',type=Path,help='directory containing dataset/ and config.json')
    p.add_argument('run',type=Path,help='new run directory or its own resumable run')
    p.add_argument('--device',default='auto')
    p.add_argument('--continue-run',action='store_true')
    a=p.parse_args()
    from .model import resolve_device
    import torch
    device,precision=resolve_device(a.device,'auto')
    if device.type not in ('cuda','xpu'):
        raise SystemExit('No usable GPU accelerator: refusing to start training on CPU.')
    cfg=a.kit/'config.json'; ds=a.kit/'dataset'; ck=a.run/'last.pt'
    if read_json(cfg)['width']!=512:raise SystemExit('Expected a new width-512 starter run, not the width-64 smoke.')
    if ck.exists()!=a.continue_run:raise SystemExit('Use a fresh run path for the 2-step check, or --continue-run for its existing last.pt.')
    backend=getattr(torch,device.type)
    print(f'GPU: {backend.get_device_name(device)} | {device} | {precision} | torch {torch.__version__}',flush=True)
    args=[sys.executable,'-m','tools.gpu.train',str(ds),str(a.run),'--config',str(cfg),'--device',str(device),'--precision',precision]
    args+=['--resume',str(ck)] if a.continue_run else ['--stop-after-steps','2']
    subprocess.run(args,check=True)
    if not ck.is_file():raise RuntimeError('Missing expected checkpoint')
    if not a.continue_run:
        print(f'GPU completed two optimizer steps. Next: rerun with --continue-run (same kit, run, and device).')
if __name__=='__main__': main()
