"""Portable, original-data infrastructure for Meepo v12."""
import hashlib,json,os
from pathlib import Path
F=42*64;MAPS=42;BUCKETS=8;INPUT=F*BUCKETS;QA=64;QO=256;CPS=400
SCHEMA='meepo-gpu-raw-v1';ENCODED='meepo-gpu-encoded-v1'
SPLITS=('test','validation','train')
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def hash_json(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write_json_atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with tmp.open('x',encoding='utf-8')as f:
  json.dump(obj,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def split_for(gid):return 'test'if gid%10==0 else 'validation'if gid%10==1 else 'train'
def safe_relative(p,root):
 root=Path(root).resolve();q=(root/Path(p)).resolve()
 if not q.is_relative_to(root):raise ValueError(f'path escapes dataset root: {p}')
 return q
