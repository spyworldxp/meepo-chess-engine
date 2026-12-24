#!/usr/bin/env python3
"""Create/verify a portable exact-resume manifest, no credentials or absolute paths.
Optionally make a bounded archive for small datasets. Large datasets can be
copied in chunks elsewhere; the same manifest verifies every file.
"""
import argparse,json,zipfile
from pathlib import Path
from .common import *
def collect(dataset,run,config):
 d=Path(dataset);r=Path(run);m=read_json(d/'dataset.json');files=[]
 def add(path,relative,expected=None):
  path=Path(path);h=digest(path)
  if expected and h!=expected:raise ValueError(f'checksum mismatch {relative}')
  files.append(dict(relative=relative,sha256=h,bytes=path.stat().st_size,local=path))
 add(d/'dataset.json','dataset/dataset.json')
 for s in m['shards']:
  add(safe_relative(s['file'],d),'dataset/'+s['file'],s['sha256'])
  add(safe_relative(s['records_file'],d),'dataset/'+s['records_file'],s['records_sha256'])
 for name in ('last.pt','best.pt','training-report.json'):
  p=r/name
  if p.exists():add(p,'run/'+name)
 if not (r/'last.pt').exists():raise FileNotFoundError('last.pt required')
 add(config,'config.json')
 code=Path(__file__).parent
 for name in ('__init__.py','train.py','model.py','stream.py','common.py','export.py','validate.py','handoff.py'):
  add(code/name,'source/tools/gpu/'+name)
 return files
def create(a):
 files=collect(a.dataset,a.run,a.config);manifest=dict(schema='meepo-resume-handoff-v1',files=[{k:v for k,v in f.items()if k!='local'}for f in files],note='Resume from trusted own run/last.pt on same code and encoded data; no absolute paths. For device/precision migration use explicit --allow-backend-change.')
 write_json_atomic(a.out,manifest)
 if a.archive:
  total=sum(f['bytes']for f in files)
  if total>a.max_archive_bytes:raise ValueError(f'Archive input {total} exceeds explicit limit {a.max_archive_bytes}; copy dataset/run separately and use manifest verification')
  with zipfile.ZipFile(a.archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
   for f in files:z.write(f['local'],f['relative'])
   z.writestr('handoff.json',json.dumps(manifest,indent=2,sort_keys=True))
  with zipfile.ZipFile(a.archive)as z:assert z.testzip() is None
  print('archive SHA256',digest(a.archive))
 print(json.dumps(dict(files=len(files),bytes=sum(x['bytes']for x in files),manifest_sha256=digest(a.out))))
def verify(a):
 root=Path(a.root);m=read_json(a.manifest);assert m['schema']=='meepo-resume-handoff-v1'
 for f in m['files']:
  p=safe_relative(f['relative'],root)
  if p.stat().st_size!=f['bytes']or digest(p)!=f['sha256']:raise ValueError(f"handoff checksum mismatch: {f['relative']}")
 print(f"Verified {len(m['files'])} portable files; resume dataset/ and run/last.pt with config.json")
def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
 c=sub.add_parser('create');c.add_argument('dataset');c.add_argument('run');c.add_argument('config');c.add_argument('out');c.add_argument('--archive');c.add_argument('--max-archive-bytes',type=int,default=100_000_000);c.set_defaults(fn=create)
 v=sub.add_parser('verify');v.add_argument('manifest');v.add_argument('root');v.set_defaults(fn=verify)
 a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
