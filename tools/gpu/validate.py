#!/usr/bin/env python3
"""Stream exact exported quantized evaluation and compare to independent Rust.
Only open named validation/test split; training never calls test.
"""
import argparse,json,math,os,struct,subprocess
from pathlib import Path
import numpy as np
import chess
from .common import *
from .stream import Data,collate

def read_model(path):
 raw=Path(path).read_bytes()
 if len(raw)<20 or raw[:8]!=b'MGPU0001':raise ValueError('bad model header')
 w,m,b,qa,qo,res=struct.unpack_from('<6H',raw,8)
 if not 32<=w<=1024 or w%16 or (m,b,qa,qo,res)!=(MAPS,BUCKETS,QA,QO,0):raise ValueError('incompatible model dimensions')
 v=np.frombuffer(raw[20:],dtype='<i2');assert len(v)==INPUT*w+3*w+2
 n=INPUT*w;rows=v[:n].reshape(INPUT,w);bias=v[n:n+w];output=v[n+w:n+3*w].reshape(2,w);tempo=v[-2:]
 assert np.max(abs(rows.astype('i4')))<=64 and np.max(abs(bias.astype('i4')))<=128 and np.max(abs(output.astype('i4')))<=512 and np.max(abs(tempo.astype('i4')))<=512
 return rows,bias,output,tempo
def td(a,b):return np.sign(a)*(np.abs(a)//b)
def predict(model,batch):
 rows,bias,output,tempo=model
 # Bounded batch, exact widened integer operations; avoids GPU-dependent
 # floating rounding, and accumulation bound is proved by the Rust loader.
 sums=np.add.reduceat(rows[batch['ids']].astype('i4'),batch['offsets'][:-1],axis=0,dtype=np.int32)+bias
 h=np.clip(sums,0,QA).astype('i8')**2;diff=h[0::2]-h[1::2]
 head=diff@output.astype('i8').T+QA*QA*tempo.astype('i8')
 p=batch['phase'].astype('i8');r=td((head[:,0]*p+head[:,1]*(24-p))*CPS,24*QA*QA*QO)
 return np.clip(batch['material'].astype('i8')+r,-29000,29000)
def logistic(x):return 1/(1+np.exp(-np.clip(x,-50,50)))
def make_wdl(cp):
 win=logistic((cp-80)/160);loss=logistic((-cp-80)/160);draw=np.maximum(1-win-loss,1e-6);v=np.column_stack((win,draw,loss));return v/v.sum(axis=1,keepdims=True)
def material(b):
 mg=[0,100,326,344,514,990,0];eg=[0,122,310,344,540,938,0];phase=min(24,sum((0,0,1,1,2,4,0)[p.piece_type] for p in b.piece_map().values()))
 a=sum(mg[p.piece_type]*(1 if p.color==b.turn else -1)for p in b.piece_map().values());e=sum(eg[p.piece_type]*(1 if p.color==b.turn else -1)for p in b.piece_map().values())
 return math.trunc((a*phase+e*(24-phase))/24),phase

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('data');p.add_argument('model');p.add_argument('report');p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--engine',help='Rust binary built with gpu-export or gpu-backbone')
 p.add_argument('--batch-positions',type=int,default=128);p.add_argument('--parity-positions',type=int,default=256)
 p.add_argument('--max-shards',type=int,default=0,help='bounded diagnostic; zero means entire specified split')
 a=p.parse_args();data=Data(a.data);mdl=read_model(a.model);assert a.batch_positions>=4 and a.parity_positions>=0
 shards=data.shards(a.split);full=len(shards);shards=shards[:a.max_shards]if a.max_shards else shards
 n=0;mae=0.;ce=0.;actual=0;outce=0.;nout=0;reg=[];pairloss=0.;pairs=0
 fens=[];want=[]
 for entry in shards:
  d=data.load(entry);ro=d['record_offsets'];part=[];count=0
  def assess(part):
   nonlocal n,mae,ce,actual,outce,nout,pairloss,pairs
   b=collate(d,part);p=predict(mdl,b);s=b['static'];cp=b['cp'][s];v=p[s];n+=len(v);mae+=np.abs(v-cp).sum()
   w=b['wdl'][s];mask=w[:,0]>=0;actual+=int(mask.sum());target=np.where(mask[:,None],w,make_wdl(cp));pred=make_wdl(v)
   ce-=float(np.sum(target*np.log(np.clip(pred,1e-8,1))))
   o=b['outcome'][s];know=np.isfinite(o);nout+=int(know.sum())
   if know.any():
    q=o[know];t=np.column_stack((q==1,q==.5,q==0));outce-=float(np.sum(t*np.log(np.clip(pred[know],1e-8,1))))
   for i,j in b['groups']:
    yy=b['cp'][i:j];pp=p[i:j]*b['sign'][i:j];reg.append(int(max(yy)-yy[np.argmax(pp)]))
   if len(b['pair_i']):
    q=p*b['sign'];logit=(q[b['pair_i']]-q[b['pair_j']])/96;targetp=logistic(b['pair_gap']/65)
    pairloss+=float(np.sum(np.logaddexp(0,logit)-targetp*logit));pairs+=len(logit)
  for i in range(len(d['kind'])):
   k=int(ro[i+1]-ro[i]);assert k<=a.batch_positions
   if part and count+k>a.batch_positions:assess(part);part=[];count=0
   part.append(i);count+=k
  if part:assess(part)
  if a.engine and len(fens)<a.parity_positions:
   with open(safe_relative(entry['records_file'],data.root),encoding='utf-8')as f:
    for i,line in enumerate(f):
     r=json.loads(line);b=collate(d,[i]);pred=predict(mdl,b);fs=[r['fen']]if r['kind']=='static'else[c['fen']for c in r['candidates']]
     for n0,fen in enumerate(fs):
      if len(fens)>=a.parity_positions:break
      assert material(chess.Board(fen))==(int(b['material'][n0]),int(b['phase'][n0])),fen
      fens.append(fen);want.append(int(pred[n0]))
     if len(fens)>=a.parity_positions:break
 if a.engine and fens:
  env=os.environ|{'MEEPO_NNUE_MODEL':str(Path(a.model).resolve())}
  got=subprocess.run([a.engine,'gpu-score'],input='\n'.join(fens)+'\n',text=True,capture_output=True,check=True,env=env)
  vals=list(map(int,got.stdout.split()));assert vals==want,(vals[:5],want[:5])
 parity=len(fens)
 result=dict(split=a.split,dataset_sha256=data.sha256,model_sha256=digest(a.model),native_binary_sha256=digest(a.engine)if a.engine else None,shards_checked=len(shards),available_shards=full,bounded_sample=len(shards)!=full,static=dict(positions=n,mae_cp=float(mae/max(1,n)),wdl_ce=ce/max(1,n),teacher_wdl_positions=actual,game_outcome_positions=nout,game_outcome_ce=outce/max(1,nout)),ranking=dict(roots=len(reg),best_fraction=float(np.mean(np.array(reg)==0))if reg else None,regret_cp=float(np.mean(reg))if reg else None,pairs=pairs,pair_ce=pairloss/max(1,pairs)),exact_native_integer_parity=parity,material_and_phase_parity=parity)
 write_json_atomic(a.report,result);print(json.dumps(result))
if __name__=='__main__':main()
