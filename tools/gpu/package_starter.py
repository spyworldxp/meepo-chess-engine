"""Make a bounded, portable, untrained v12 starter archive without reading a model.
Includes only allowlisted training source and manifest-named inputs. Run from
the checkout root with audited --dataset, exact --raw roots, and a new output ZIP.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import zipfile
from .common import digest, read_json, safe_relative

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--raw',type=Path,nargs='+',required=True);p.add_argument('--audit',type=Path,required=True)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; files={}
    def add(name,path,h=None):
        if name in files or (h and digest(path)!=h):
            raise ValueError(f'duplicate or mismatched asset: {name}')
        files[name]=Path(path)
    if a.output.exists():raise FileExistsError(a.output)
    ds=read_json(a.dataset/'dataset.json')
    audit=read_json(a.audit)
    if audit['dataset_sha256']!=digest(a.dataset/'dataset.json'):raise ValueError('wrong audit')
    add('dataset/dataset.json',a.dataset/'dataset.json');add('starter-audit.json',a.audit)
    add('config.json',repo/'configs/gpu-scale.json')
    add('README.md',repo/'docs/v12-gpu/STARTER.md')
    add('verify_kit.py',repo/'tools/gpu/verify_starter_kit.py')
    for stem in ('__init__','common','model','train','stream','export','validate','start_starter','audit_starter','pack','import_legacy'):
        path=f'tools/gpu/{stem}.py';add('source/'+path,repo/path)
    for name,h in zip(('openings-scale-screen.txt','openings-scale-confirmation.txt'),ds['settings']['books_sha256'],strict=True):
        path='tools/'+name;add('source/'+path,repo/path,h)
    for e in ds['shards']:
        for f,h in ((e['file'],e['sha256']),(e['records_file'],e['records_sha256'])):
            add('dataset/'+f,safe_relative(f,a.dataset),h)
    rawhs=[]
    for i,root in enumerate(a.raw):
        for m in sorted(root.glob('*.manifest.json')):
            meta=read_json(m);rawhs.append(digest(m));prefix=f'raw/cohort-{i}/'
            add(prefix+m.name,m);add(prefix+meta['file'],safe_relative(meta['file'],root),meta['sha256'])
    if sorted(rawhs)!=sorted(ds['settings']['raw_manifest_sha256']):raise ValueError('wrong raw shards')
    if sum(x.stat().st_size for x in files.values())>256*1024**2:raise ValueError('starter larger than bounded 256MiB')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    kit=dict(schema='meepo-gpu-untrained-starter-v1',width=512,git_commit=commit,
             source_branch='research/v12-gpu-starter',dataset_sha256=audit['dataset_sha256'],training_steps=0,
             files={n:digest(f) for n,f in sorted(files.items())})
    def write(z,n,raw):
        zi=zipfile.ZipInfo(n,date_time=(2026,12,24,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(zi,raw)
    tmp=a.output.with_name(a.output.name+f'.{os.getpid()}.tmp')
    with zipfile.ZipFile(tmp,'x') as z:
        for n,f in sorted(files.items()):write(z,n,f.read_bytes())
        write(z,'kit-manifest.json',(json.dumps(kit,sort_keys=True,indent=2)+'\n').encode())
    os.replace(tmp,a.output)
    print(f'{a.output.name}: {a.output.stat().st_size} B, SHA256={digest(a.output)}, source={commit}')
if __name__=='__main__': main()
