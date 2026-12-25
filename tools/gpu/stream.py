"""Bounded encoded-shard reader; shuffle only shards and local records.
Ranking groups stay intact in batches. Paths relative to dataset.json.
"""
import json
from pathlib import Path
import numpy as np
from .common import digest,read_json,safe_relative,ENCODED,INPUT
class Data:
 def __init__(self,root):
  self.root=Path(root);self.manifest=read_json(self.root/'dataset.json');assert self.manifest['schema']==ENCODED
  self.sha256=digest(self.root/'dataset.json');self.verified=set()
 def shards(self,split):return [x for x in self.manifest['shards']if x['split']==split]
 def load(self,entry):
  path=safe_relative(entry['file'],self.root)
  if str(path)not in self.verified:
   assert digest(path)==entry['sha256'] and digest(safe_relative(entry['records_file'],self.root))==entry['records_sha256'];self.verified.add(str(path))
  with np.load(path,allow_pickle=False)as z:d={k:z[k]for k in z.files}
  n=len(d['cp']);ro=d['record_offsets'];off=d['offsets']
  assert n==entry['positions'] and len(ro)==entry['records']+1 and ro[0]==0 and ro[-1]==n and np.all(np.diff(ro)>0)
  assert len(off)==2*n+1 and off[0]==0 and off[-1]==len(d['ids']) and np.all(np.diff(off)>0)
  assert d['ids'].max()<INPUT and len(d['kind'])==len(ro)-1 and np.max(d['phase'])<=24
  return d
 def batches(self,split,seed,epoch,max_positions,shuffle=True,deep_rank_repeats=1):
  if not 1<=deep_rank_repeats<=32:raise ValueError('deep rank repeats must be 1..32')
  if split!='train'and deep_rank_repeats!=1:raise ValueError('no repeat sampling on validation/test')
  rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,{'train':1,'validation':2,'test':3}[split]]))
  shards=self.shards(split)
  if shuffle:shards=[shards[i]for i in rng.permutation(len(shards))]
  for entry in shards:
   d=self.load(entry);order=np.arange(len(d['kind']))
   # Explicit training presentations, not fabricated unique rows. Keep
   # every ranking group intact. Only auditor-tagged V17 deep roots repeat.
   if split=='train'and entry.get('component')=='deep'and deep_rank_repeats>1:
    rank=order[d['kind']==1];order=np.concatenate((order,np.tile(rank,deep_rank_repeats-1)))
   if shuffle:rng.shuffle(order)
   ro=d['record_offsets'];part=[];count=0
   for i in order:
    n=int(ro[i+1]-ro[i])
    if n>max_positions:raise ValueError('ranking group larger than max_positions')
    if part and count+n>max_positions:
     yield collate(d,part);part=[];count=0
    part.append(int(i));count+=n
   if part:yield collate(d,part)
def collate(d,records):
 ro=d['record_offsets'];ids=[];offset=[0];positions=[];static=[];group=[];pi=[];pj=[];gap=[];weights=[]
 for rec in records:
  start=len(positions);r=range(int(ro[rec]),int(ro[rec+1]));kind=int(d['kind'][rec])
  for pos in r:
   positions.append(pos);static.append(kind==0)
   for k in (2*pos,2*pos+1):
    a,b=map(int,d['offsets'][k:k+2]);ids.append(d['ids'][a:b]);offset.append(offset[-1]+b-a)
  end=len(positions)
  if kind==1:
   group.append((start,end));pp=[]
   for a in range(start,end):
    for b in range(a+1,end):
     g=float(d['cp'][positions[a]]-d['cp'][positions[b]])
     if abs(g)<12:continue
     pp.append((a,b,g))
   for a,b,g in pp:pi.append(a);pj.append(b);gap.append(g);weights.append(min(2.,max(.25,abs(g)/65))/len(pp))
 ix=np.array(positions)
 return dict(ids=np.concatenate(ids).astype('i8'),offsets=np.array(offset,'i8'),phase=d['phase'][ix].astype('f4'),material=d['material'][ix].astype('f4'),cp=d['cp'][ix],wdl=d['wdl'][ix],outcome=d['outcome'][ix],sign=d['sign'][ix].astype('f4'),static=np.array(static,'bool'),groups=np.array(group,'i4').reshape(-1,2),pair_i=np.array(pi,'i8'),pair_j=np.array(pj,'i8'),pair_gap=np.array(gap,'f4'),pair_weight=np.array(weights,'f4'))
def to_torch(batch,device):
 import torch
 b={}
 for k,v in batch.items():
  if k=='groups':continue
  x=torch.from_numpy(v)
  if device.type=='cuda':x=x.pin_memory()
  b[k]=x.to(device,non_blocking=device.type=='cuda')
 return b
