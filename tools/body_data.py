#!/usr/bin/env python3
"""Build disjoint original static/ranking datasets and sparse Rust feature cache.
Static labels are own historical teacher positions; no external game corpus.
The binary encoder is independently checked by verify_body_features.py.
"""
import argparse, collections, hashlib, json, struct, subprocess
from pathlib import Path
import chess
import numpy as np
import scipy.sparse as sp

H=128;MAPS=42;F=MAPS*64;BUCKETS=8;INPUT=BUCKETS*F;QA=64;QO=256;CPS=400
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def key(f):return ' '.join(chess.Board(f).fen().split()[:4])
def read(path):return [json.loads(l)for l in Path(path).read_text().splitlines()]
def encode(encoder,fens):
 proc=subprocess.run([encoder,'body-features'],input=('\n'.join(fens)+'\n').encode(),capture_output=True,check=True)
 raw=memoryview(proc.stdout);pos=0;idx=[];ptr=[0];base=[];phase=[]
 for _ in fens:
  b,p=struct.unpack_from('<iH',raw,pos);pos+=6;base.append(b);phase.append(p)
  for side in (0,1):
   n,=struct.unpack_from('<H',raw,pos);pos+=2;v=np.frombuffer(raw[pos:pos+n*2],dtype='<u2').astype('i4');pos+=n*2
   assert n and v.max()<INPUT and len(np.unique(v))==n
   idx.extend(v.tolist());ptr.append(len(idx))
 assert pos==len(raw)
 x=sp.csr_matrix((np.ones(len(idx),'f'),np.array(idx,'i4'),np.array(ptr,'i4')),shape=(2*len(fens),INPUT));x.sort_indices()
 return x,np.array(base,'i4'),np.array(phase,'i4')
def factor(x):
 shared=sp.csr_matrix((x.data.copy(),x.indices%F,x.indptr.copy()),shape=(x.shape[0],F));shared.sort_indices()
 return sp.hstack([shared,x],format='csr',dtype='f')
def pack(out,encoder,rows,fens):
 x,b,p=encode(encoder,fens)
 np.savez_compressed(str(out)+'.npz',data=x.data,indices=x.indices,indptr=x.indptr,shape=x.shape,base=b,phase=p)
 print(out,len(fens),'positions',x.nnz,'sparse active entries',flush=True)
def unpack(path):
 a=np.load(str(path)+'.npz');x=sp.csr_matrix((a['data'],a['indices'],a['indptr']),shape=tuple(a['shape']))
 return x,a['base'],a['phase']
def assemble(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 rank=read(a.ranking);rank_keys=set();books=set()
 for f in a.books:
  for l in Path(f).read_text().splitlines():
   if not l or l.startswith('#'):continue
   b=chess.Board()
   for s in l.split():b.push_uci(s)
   books.add(key(b.fen()))
 for r in rank:
  rank_keys.add(key(r['root']))
  for c in r['candidates']:rank_keys.add(key(c['leaf']))
 assert not books&rank_keys
 static=[];counts=collections.Counter();seen=set(books)|rank_keys;raw=[]
 # Give independent static test priority, then validation, then train.
 for source,p in [('independent',a.independent),*[(f'static{i}',p)for i,p in enumerate(a.static)]]:
  for r in read(p):
   split='test'if source=='independent'else ('train'if r['split']=='train'else 'validation')
   raw.append(dict(fen=r['fen'],white_cp=int(r['white_cp']),game=f"{source}:{r['game']}",split=split,source=source,tactical=bool(r.get('tactical',False))))
 for split in ('test','validation','train'):
  for r in raw:
   if r['split']!=split:continue
   b=chess.Board(r['fen']);assert b.is_valid()
   k=' '.join(b.fen().split()[:4])
   if k in seen:counts['dropped_'+split]+=1;continue
   seen.add(k);r['teacher_cp']=r['white_cp']*(1 if b.turn else -1);static.append(r);counts[split]+=1
 groups={s:{r['game']for r in static if r['split']==s}for s in ('train','validation','test')}
 assert not groups['train']&groups['validation'] and not groups['train']&groups['test'] and not groups['validation']&groups['test']
 (out/'static.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in static))
 # Preserve exact ranking corpus supplied to training; separate whole-game
 # splits are fixed by its original generation audit.
 (out/'ranking.jsonl').write_bytes(Path(a.ranking).read_bytes())
 pack(out/'static-features',a.encoder,static,[r['fen']for r in static])
 pack(out/'ranking-features',a.encoder,rank,[c['leaf']for r in rank for c in r['candidates']])
 meta=dict(counts=dict(counts),static_games={s:len(v)for s,v in groups.items()},ranking_roots=len(rank),ranking_split_counts=dict(collections.Counter(r['split']for r in rank)),static_ranking_exact_overlap=0,benchmark_positions_excluded=len(books),input_sha256={str(p):sha(p)for p in [a.encoder,a.independent,*a.static,a.ranking,*a.books]},static_sha256=sha(out/'static.jsonl'),ranking_sha256=sha(out/'ranking.jsonl'),static_features_sha256=sha(out/'static-features.npz'),ranking_features_sha256=sha(out/'ranking-features.npz'),architecture=dict(hidden=H,maps=MAPS,buckets=BUCKETS))
 (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('encoder');p.add_argument('out');p.add_argument('--static',nargs='+',required=True);p.add_argument('--independent',required=True);p.add_argument('--ranking',required=True);p.add_argument('--books',nargs='+',required=True);a=p.parse_args();assemble(a)
if __name__=='__main__':main()
