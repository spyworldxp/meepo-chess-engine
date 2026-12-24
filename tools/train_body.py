#!/usr/bin/env python3
"""Train original 128-wide factorized sparse neural body atop frozen MIT anchor.
Static teacher residual is calibrated on train only; jointly fine-tune with
whole-root deeper PV-leaf move preferences. Quantized validation selection,
separate test groups, resumable optimizer and exact integer export.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from body_data import H,F,BUCKETS,INPUT,QA,QO,CPS,sha,read,factor,unpack

def td(a,b):return np.sign(a)*(np.abs(a)//b)
def idx2(i):return np.column_stack((2*i,2*i+1)).ravel()
def gate(base):return np.maximum(0.,1-np.abs(base)/1200).astype('f')
def phase_f(phase):return phase.astype('f')/24
def quant(params,gain=1.0):
 w,b,o,t=params
 fused=w[F:].reshape(BUCKETS,F,H)+w[:F]
 qw=np.clip(np.rint(fused.reshape(INPUT,H)*QA),-64,64).astype('<i2')
 qb=np.clip(np.rint(b*QA),-128,128).astype('<i2')
 qo=np.clip(np.rint(o*QO*gain),-512,512).astype('<i2')
 qt=np.clip(np.rint(t*QO*gain),-512,512).astype('<i2')
 return qw,qb,qo,qt
def raw_model(q):
 w,b,o,t=q;return b'MBODY001'+w.tobytes()+b.tobytes()+o.T.copy().tobytes()+t.tobytes()
def parse_model(raw):
 assert raw[:8]==b'MBODY001';v=np.frombuffer(raw[8:],dtype='<i2')
 assert len(v)==INPUT*H+H+2*H+2
 n=INPUT*H;return v[:n].reshape(INPUT,H),v[n:n+H],v[n+H:n+3*H].reshape(2,H).T.copy(),v[-2:]
def qpredict(q,x,ids,phase,base):
 w,b,o,t=q;out=np.empty(len(ids),'i8');wi=w.astype('i4')
 for st in range(0,len(ids),1024):
  ii=ids[st:st+1024];z=x[idx2(ii)].astype('i4')@wi+b.astype('i4')
  h=np.clip(z,0,QA).astype('i8')**2
  diff=h[0::2]-h[1::2];heads=diff@o.astype('i8')+QA*QA*t.astype('i8')
  p=phase[ii].astype('i8');raw=td((heads[:,0]*p+heads[:,1]*(24-p))*CPS,24*QA*QA*QO)
  out[st:st+len(ii)]=td(np.clip(raw,-180,180)*np.maximum(0,1200-np.abs(base[ii])),1200)
 return out
def forward(params,x,phase,base,qat):
 w,b,o,t=params
 if qat:
  q=quant(params);wf=w.copy()
  wf[F:]=(q[0].reshape(BUCKETS,F,H).astype('f')/QA-w[:F]).reshape(INPUT,H)
  bf=q[1].astype('f')/QA;of=q[2].astype('f')/QO;tf=q[3].astype('f')/QO
 else:wf,bf,of,tf=w,b,o,t
 z=x@wf+bf;c=np.clip(z,0,1);h=c*c;diff=h[0::2]-h[1::2]
 mix=np.column_stack((phase,1-phase));heads=diff@of+tf;raw=np.sum(heads*mix,axis=1);g=gate(base);pred=np.clip(raw,-.45,.45)*g
 return pred,(z,c,diff,mix,raw,g,of)
def backward(params,x,d,cache):
 w,b,o,t=params;z,c,diff,mix,raw,g,of=cache
 d=d*g*(np.abs(raw)<.45);head=d[:,None]*mix
 go=diff.T@head+.0004*o
 gh=head@of.T;gz=np.empty_like(z);gz[0::2]=gh;gz[1::2]=-gh;gz*=2*c*((z>0)&(z<1))
 gw=np.asarray(x.T@gz)+.00003*w
 gw[F:]+=.00015*w[F:]
 return [gw,gz.sum(axis=0),go,head.sum(axis=0)]
def calibration(base,y,ids):
 knots=np.arange(-1800,1801,40);b=base[ids];t=y[ids]
 med=[]
 for k in knots:
  near=np.argpartition(np.abs(b-k),min(499,len(b)-1))[:min(500,len(b))]
  med.append(np.median(t[near]))
 centers=gaussian_filter1d(np.array(med,'f'),1.1)
 # Monotone calibration is an independent score-only control. Keep its
 # correction out of the exported anchor to isolate new positional signal.
 centers=np.maximum.accumulate(centers)
 return np.interp(base,knots,centers).astype('f'),knots.tolist(),centers.tolist()
def static_metrics(y,p):
 return dict(mae=float(np.mean(np.abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))))
class Ranking:
 def __init__(self,rows):
  self.rows=rows;self.groups=[];self.cp=[];self.teacher=[];self.initial=[];self.sign=[];self.splits=[];self.fens=[]
  n=0
  for r in rows:
   start=n
   for c in r['candidates']:
    self.cp.append(c['baseline_cp']);self.teacher.append(c['teacher_cp']);self.initial.append(c['initial_cp']);self.sign.append(c['leaf_root_sign']);self.fens.append(c['leaf']);n+=1
   self.groups.append(np.arange(start,n));self.splits.append(r['split'])
  self.cp=np.array(self.cp);self.teacher=np.array(self.teacher);self.initial=np.array(self.initial);self.sign=np.array(self.sign);self.splits=np.array(self.splits)
  self.pairs=[];I=[];J=[];R=[];W=[]
  for k,ids in enumerate(self.groups):
   q=[]
   for l,i in enumerate(ids):
    for j in ids[l+1:]:
     gap=self.teacher[i]-self.teacher[j]
     if abs(gap)<12:continue
     i0,j0=(i,j)if gap>0 else(j,i)
     rel=.45 if self.initial[i0]-self.initial[j0]<0 else 1.
     q.append((i0,j0,rel*min(2,max(.25,abs(gap)/65))*(1.2 if rows[k]['deep'] else 1.)))
   start=len(I)
   for i,j,w in q:I.append(i);J.append(j);R.append(k);W.append(w/len(q))
   self.pairs.append(np.arange(start,len(I)))
  self.I=np.array(I);self.J=np.array(J);self.R=np.array(R);self.W=np.array(W,'f')
  self.T=expit((self.teacher[self.I]-self.teacher[self.J])/65).astype('f')
 def selection(self,roots):
  ids=np.concatenate([self.groups[r]for r in roots]);pairs=np.concatenate([self.pairs[r]for r in roots])
  rev=np.full(len(self.cp),-1,'i4');rev[ids]=np.arange(len(ids))
  return ids,rev[self.I[pairs]],rev[self.J[pairs]],self.T[pairs],self.W[pairs]
 def metric(self,pred,split):
  roots=np.where(self.splits==split)[0];ids=np.concatenate([self.groups[r]for r in roots])
  ix=self.splits[self.R]==split;p=(pred[self.I[ix]]-pred[self.J[ix]])/96
  reg=[]
  for k in roots:
   g=self.groups[k];pick=g[np.argmax(pred[g])];reg.append(int(self.teacher[g].max()-self.teacher[pick]))
  return dict(roots=len(roots),pairs=int(ix.sum()),best_fraction=float(np.mean(np.array(reg)==0)),teacher_regret_cp=float(np.mean(reg)),pair_accuracy=float(np.mean(p>0)+.5*np.mean(p==0)),pair_cross_entropy=float(np.average(np.logaddexp(0,p)-self.T[ix]*p,weights=self.W[ix])))
def save_state(path,params,m,v,epoch,step,rng,best,best_loss,history,fingerprint):
 tmp=Path(str(path)+'.tmp')
 with tmp.open('wb')as f:
  np.savez(f,**{f'p{i}':a for i,a in enumerate(params)},**{f'm{i}':a for i,a in enumerate(m)},**{f'v{i}':a for i,a in enumerate(v)},epoch=epoch,step=step,rng=json.dumps(rng.bit_generator.state),best=np.frombuffer(best,dtype='u1'),best_loss=best_loss,history=json.dumps(history),fingerprint=fingerprint)
  f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('data');p.add_argument('model');p.add_argument('report');p.add_argument('checkpoint');p.add_argument('--epochs',type=int,default=12);p.add_argument('--static-epochs',type=int,default=6);p.add_argument('--batch',type=int,default=2048);p.add_argument('--seed',type=int,default=118718)
 p.add_argument('--resume',action='store_true')
 p.add_argument('--target-mode',choices=['calibrated','raw'],default='calibrated')
 p.add_argument('--rank-weight',type=float,default=.15)
 p.add_argument('--selection',choices=['composite','rank'],default='composite')
 p.add_argument('--validation-only',action='store_true')
 a=p.parse_args();assert 1<=a.static_epochs<a.epochs and a.batch>0 and a.rank_weight>0
 folder=Path(a.data);meta=json.loads((folder/'manifest.json').read_text())
 assert sha(folder/'static.jsonl')==meta['static_sha256'] and sha(folder/'ranking.jsonl')==meta['ranking_sha256']
 assert sha(folder/'static-features.npz')==meta['static_features_sha256'] and sha(folder/'ranking-features.npz')==meta['ranking_features_sha256']
 fingerprint=hashlib.sha256(json.dumps(dict(data=meta,epochs=a.epochs,static_epochs=a.static_epochs,batch=a.batch,seed=a.seed,target_mode=a.target_mode,rank_weight=a.rank_weight,selection=a.selection,validation_only=a.validation_only,code=sha(__file__)),sort_keys=True).encode()).hexdigest()
 sr=read(folder/'static.jsonl');rr=Ranking(read(folder/'ranking.jsonl'))
 sx,sb,sp0=unpack(folder/'static-features');rx,rb,rp=unpack(folder/'ranking-features')
 assert len(sr)==len(sb) and len(rr.cp)==len(rb)
 Xs=factor(sx);Xr=factor(rx);print('feature matrices',Xs.shape,Xr.shape,flush=True)
 sy=np.array([r['teacher_cp']for r in sr],'f');ss=np.array([r['split']for r in sr]);sw=(.25+.75/(1+(sb/500.)**2)).astype('f')*np.array([1.15 if r['tactical'] else 1. for r in sr],'f')
 tr=np.flatnonzero(ss=='train');va=np.flatnonzero(ss=='validation');rt=np.flatnonzero(rr.splits=='train');rv=np.concatenate([rr.groups[r]for r in np.where(rr.splits=='validation')[0]])
 cal,knots,centers=calibration(sb,sy,tr);target=np.clip((sy-(cal if a.target_mode=='calibrated' else sb))/CPS,-1.25,1.25).astype('f')
 base_static=static_metrics(sy[va],cal[va]);base_rank=rr.metric(rr.cp,'validation')
 def validation(q):
  c=qpredict(q,sx,va,sp0,sb);d=qpredict(q,rx,rv,rp,rb)
  s=static_metrics(sy[va],cal[va]+c);p=rr.cp.copy();p[rv]+=rr.sign[rv]*d;r=rr.metric(p,'validation')
  loss=((s['mae']-base_static['mae'])/CPS+.6*(r['pair_cross_entropy']-base_rank['pair_cross_entropy']) if a.selection=='composite' else (r['pair_cross_entropy']-base_rank['pair_cross_entropy'])+.05*(s['mae']-base_static['mae'])/CPS)
  return loss,s,r
 rng=np.random.default_rng(a.seed);w=rng.normal(0,.018,(F+INPUT,H)).astype('f');w[F:]*=.4
 params=[w,np.full(H,.3,'f'),rng.normal(0,.018,(H,2)).astype('f'),np.zeros(2,'f')]
 m=[np.zeros_like(x)for x in params];v=[np.zeros_like(x)for x in params]
 start=1;step=0;best_loss=float('inf');best=b'';history=[]
 if a.resume:
  q=np.load(a.checkpoint,allow_pickle=False);assert str(q['fingerprint'])==fingerprint
  params=[q[f'p{i}']for i in range(4)];m=[q[f'm{i}']for i in range(4)];v=[q[f'v{i}']for i in range(4)]
  rng.bit_generator.state=json.loads(str(q['rng']));start=int(q['epoch'])+1;step=int(q['step']);best=q['best'].tobytes();best_loss=float(q['best_loss']);history=json.loads(str(q['history']))
 for epoch in range(start,a.epochs+1):
  clock=time.monotonic();sorder=rng.permutation(tr);rorder=rng.permutation(rt)
  ns=(len(sorder)+a.batch-1)//a.batch;rbatches=np.array_split(rorder,ns)
  joint=epoch>a.static_epochs;qat=epoch>=4
  lr=.0022*(1-.6*(epoch-1)/max(1,a.epochs-1))
  for i,offset in enumerate(range(0,len(sorder),a.batch)):
   ids=sorder[offset:offset+a.batch];xb=Xs[idx2(ids)];ph=phase_f(sp0[ids]);base=sb[ids];n=len(ids)
   if joint:
    rid,ii,jj,yt,wt=rr.selection(rbatches[i]);xb=sp.vstack([xb,Xr[idx2(rid)]],format='csr');ph=np.concatenate([ph,phase_f(rp[rid])]);base=np.concatenate([base,rb[rid]])
   pred,cache=forward(params,xb,ph,base,qat)
   e=pred[:n]-target[ids];d=np.clip(e,-.35,.35)*sw[ids]/sw[ids].sum()
   if joint:
    root_cp=rr.cp[rid]+rr.sign[rid]*pred[n:]*CPS;logits=(root_cp[ii]-root_cp[jj])/96
    de=(expit(logits)-yt)*wt/wt.sum()
    dd=(np.bincount(ii,weights=de,minlength=len(rid))-np.bincount(jj,weights=de,minlength=len(rid)))*rr.sign[rid]*(CPS/96)*a.rank_weight
    d=np.concatenate([d,dd.astype('f')])
   grads=backward(params,xb,d,cache);step+=1
   for k,(p0,g)in enumerate(zip(params,grads)):
    m[k]*=.9;m[k]+=.1*g;v[k]*=.999;v[k]+=.001*g*g;p0-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-7)
   np.clip(params[0],-.45,.45,out=params[0]);np.clip(params[1],-1.5,1.5,out=params[1]);np.clip(params[2],-1.8,1.8,out=params[2]);np.clip(params[3],-.25,.25,out=params[3])
  # Zero is a conceptual competitor; retain the best *nonzero* prototype
  # even if rejected, so an honest actual game comparison remains possible.
  opts=[]
  for gain in (.25,.5,1.,1.25):
   q=quant(params,gain);loss,s,r=validation(q)
   opts.append((loss,gain,q,s,r))
  loss,gain,q,s,r=min(opts,key=lambda u:u[0]);history.append(dict(epoch=epoch,joint=joint,qat=qat,gain=gain,score=loss,calibrated_static=s,preference=r,seconds=round(time.monotonic()-clock,1)))
  if loss<best_loss:best_loss=loss;best=raw_model(q)
  save_state(a.checkpoint,params,m,v,epoch,step,rng,best,best_loss,history,fingerprint)
  print('epoch',epoch,'joint',joint,'QAT',qat,'validation',round(loss,6),'MAE',round(s['mae'],3),'rank CE',round(r['pair_cross_entropy'],6),'sec',history[-1]['seconds'],flush=True)
 q=parse_model(best);Path(a.model).write_bytes(best)
 cs=qpredict(q,sx,np.arange(len(sb)),sp0,sb);cr=qpredict(q,rx,np.arange(len(rb)),rp,rb);pr=rr.cp+rr.sign*cr
 stat={}
 splits=('train','validation')if a.validation_only else ('train','validation','test')
 for s in splits:
  ix=np.flatnonzero(ss==s);stat[s]=dict(rows=len(ix),base=static_metrics(sy[ix],sb[ix]),calibration_only=static_metrics(sy[ix],cal[ix]),body_only=static_metrics(sy[ix],sb[ix]+cs[ix]),calibrated_body=static_metrics(sy[ix],cal[ix]+cs[ix]))
 ranking={s:dict(baseline=rr.metric(rr.cp,s),candidate=rr.metric(pr,s))for s in splits}
 sel=np.concatenate([rng.choice(np.flatnonzero(ss==s),128,replace=False)for s in splits])
 rpool=np.concatenate([rr.groups[r]for r in np.where(np.isin(rr.splits,splits))[0]])
 rsel=rng.choice(rpool,128,replace=False)
 parity=Path(a.report).with_suffix('.parity.tsv');parity.write_text(''.join(f"{sr[i]['fen']}\t{int(sb[i])}\t{int(cs[i])}\n"for i in sel)+''.join(f"{rr.fens[i]}\t{int(rb[i])}\t{int(cr[i])}\n"for i in rsel))
 report=dict(architecture='original 128-wide sparse factorized piece/interaction/8 king bucket embeddings, two tapered nonlinear heads and frozen MIT Akimbo anchor',trainable_params=int(sum(p.size for p in params)),exported_params=int(sum(x.size for x in q)),nonzero_embedding_weights=int(np.count_nonzero(q[0])),nonzero_output_weights=int(np.count_nonzero(q[2])),selection=('validation residual MAE/400 + 0.6*difference in paired rank CE'if a.selection=='composite'else 'validation pair CE plus 0.05-scaled calibrated residual MAE')+'; zero baseline competitor',target_mode=a.target_mode,rank_weight=a.rank_weight,validation_only=a.validation_only,validation_eligible=best_loss<0,best_epoch=min(history,key=lambda r:r['score'])['epoch'],best_gain=min(history,key=lambda r:r['score'])['gain'],best_loss=best_loss,static=stat,ranking=ranking,calibration=dict(knots=knots,centers=centers),data_manifest=meta,epochs=history,model_sha256=hashlib.sha256(best).hexdigest(),fingerprint=fingerprint)
 Path(a.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k not in ('epochs','calibration','data_manifest')},indent=2))
if __name__=='__main__':main()
