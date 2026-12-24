#!/usr/bin/env python3
"""Train a low-cost original output-head adapter using *within-position* move
preferences. Target is held-out move ordering, not centipawn scale. For each
candidate, approximate a change in shallow minimax score by the signed change
in frozen Meepo's static evaluation at the end of its own searched PV.
Tree changes and cutoffs are not differentiable here: validate in real games."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from train_teacher_head import get,native,D

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('engine');p.add_argument('akimbo');p.add_argument('data');p.add_argument('model');p.add_argument('report');p.add_argument('--seed',type=int,default=8341);p.add_argument('--epochs',type=int,default=90);p.add_argument('--quarter',action='store_true');a=p.parse_args()
 roots=[json.loads(l)for l in Path(a.data).read_text().splitlines()]
 leaves=[];sc=[];tc=[];sg=[];ix=[];splits=[]
 for r in roots:
  start=len(leaves)
  for c in r['candidates']:
   leaves.append(dict(fen=c['leaf'],white_cp=0));sc.append(c['baseline_cp']);tc.append(c['teacher_cp']);sg.append(c['leaf_root_sign'])
  ix.append(np.arange(start,len(leaves)));splits.append(r['split'])
 assert len(set(r['root'] for r in roots))==len(roots)
 grp={k:{r['game']for r in roots if r['split']==k}for k in ('train','validation','test')};assert not(grp['train']&grp['validation']or grp['train']&grp['test']or grp['validation']&grp['test'])
 m,_=get(a.engine,leaves);zero=np.zeros(D,dtype=np.int32);assert np.array_equal(native(m,zero),m['base'])
 sc=np.array(sc);tc=np.array(tc);sg=np.array(sg);sp=np.array(splits)
 ax=m['x'].astype('float32')/255;ax*=ax;ax*=((m['mat'].astype('float32')/1024)*(400/64)/96*sg)[:,None]
 I=[];J=[];R=[];ww=[]
 for k,ids in enumerate(ix):
  for n,i in enumerate(ids):
   for j in ids[n+1:]:
    gap=tc[i]-tc[j]
    if abs(gap)<12:continue
    if gap<0:i0,j0=j,i
    else:i0,j0=i,j
    I.append(i0);J.append(j0);R.append(k);ww.append(min(2.5,max(.2,abs(gap)/70)))
 I=np.array(I);J=np.array(J);R=np.array(R);wt=np.array(ww,'f');P=ax[I]-ax[J];b=(sc[I]-sc[J])/96;true=np.clip((tc[I]-tc[J])/65,0,12);py=1/(1+np.exp(-true));tr=sp[R]=='train'
 def met(scores,split):
  ids=np.where(sp==split)[0];pidx=sp[R]==split;pred=(scores[I[pidx]]-scores[J[pidx]])/96
  acc=[];reg=[]
  for k in ids:
   ids0=ix[k];pick=ids0[np.argmax(scores[ids0])];reg.append(int(max(tc[ids0])-tc[pick]));acc.append(reg[-1]==0)
  return dict(roots=len(ids),pairs=int(pidx.sum()),best_fraction=round(float(np.mean(acc)),5),teacher_regret_cp=round(float(np.mean(reg)),4),pair_accuracy=round(float(np.mean(pred>0)+.5*np.mean(pred==0)),5),pair_cross_entropy=round(float(np.average(np.logaddexp(0,pred)-py[pidx]*pred,weights=wt[pidx])),8))
 orig=np.frombuffer(Path(a.akimbo).read_bytes(),dtype='<i2',count=D,offset=(3072+1)*1024*2).astype('i4')
 scale=4 if a.quarter else 1
 def quant(vec):
  return (np.clip(np.rint(vec*4),-24,24) if a.quarter else np.clip(np.rint(vec),np.maximum(-6,-128-orig),np.minimum(6,128-orig))).astype('i4')
 def calc(mm,ds):
  if not a.quarter:return native(mm,ds)
  out=[]
  for start in range(0,len(mm),1024):
   t=mm[start:start+1024];u=t['x'].astype('i4');total=t['sum'].astype('i8')*4+np.einsum('ij,j->i',u*u,ds,dtype=np.int64);div=lambda x,y:np.sign(x)*(np.abs(x)//y)
   z=div(total,4).astype('i4').astype('i8');raw=div((div(z,255)+t['offset'].astype('i8'))*400,255*64)
   out.extend(np.clip(div(raw*t['mat'].astype('i8'),1024),-29000,29000))
  return np.array(out)
 rng=np.random.default_rng(a.seed);co=np.zeros(D,'f');mom=co.copy();v=co.copy();it=0;best=None;log=[];val0=met(sc,'validation')
 # Two predeclared inductive biases: individual small deltas and a tied
 # antisymmetric component across our/opponent perspectives.
 for epoch in range(a.epochs):
  for sel in np.array_split(rng.permutation(np.where(tr)[0]),max(1,sum(tr)//128)):
   w=co if epoch<6 else co+.6*(quant(co)/scale-co)
   z=b[sel]+P[sel]@w;pr=1/(1+np.exp(-np.clip(z,-25,25)));d=(pr-py[sel])*wt[sel]/wt[sel].sum()
   g=P[sel].T@d + .0009*co
   tie=.0003*(co[:D//2]+co[D//2:]);g[:D//2]+=tie;g[D//2:]+=tie
   it+=1;mom=.9*mom+.1*g;v=.999*v+.001*g*g;co-=.04/(1+.025*epoch)*(mom/(1-.9**it))/(np.sqrt(v/(1-.999**it))+1e-7);np.clip(co,-6,6,out=co)
  opts=[]
  for gain in (.25,.5,.75,1.,1.25):
   ds=quant(co*gain)
   if not np.any(ds):continue
   ss=sc+sg*(calc(m,ds)-m['base']);me=met(ss,'validation');opts.append((me['pair_cross_entropy'],int(np.sum(ds*ds)),gain,ds.copy(),me))
  if opts:
   score,pen,gain,ds,me=min(opts,key=lambda a:(a[0],a[1]));log.append({'epoch':epoch+1,'gain':gain,**me})
   if best is None or (score,pen)<best[:2]:best=(score,pen,epoch+1,gain,ds)
 if best is None:raise RuntimeError('No nonzero legal adapter')
 loss,_,epoch,gain,d=best;ss=sc+sg*(calc(m,d)-m['base']);raw=(b'MHQ40001' if a.quarter else b'MHEAD001')+d.astype('i1').tobytes();Path(a.model).write_bytes(raw)
 report=dict(objective='within-position pairwise teacher preference via frozen Meepo PV leaves',selected_by='game-disjoint validation pair cross-entropy; test untouched during fit',seed=a.seed,epochs=a.epochs,best_epoch=epoch,gain=gain,units_per_original_weight=scale,changed_weights=int(np.count_nonzero(d)),max_abs_delta=int(np.abs(d).max()),data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),model_sha256=hashlib.sha256(raw).hexdigest(),splits={k:dict(games=len(grp[k]),baseline=met(sc,k),adapter=met(ss,k))for k in grp},validation_beats_zero=bool(loss<val0['pair_cross_entropy']),epochs_log=log)
 Path(a.report).write_text(json.dumps(report,indent=2)+'\n')
 sel=rng.choice(len(leaves),min(len(leaves),256),replace=False);pred=calc(m[sel],d);Path(a.report).with_suffix('.parity.tsv').write_text(''.join(f"{leaves[i]['fen']}\t{int(z)}\n"for i,z in zip(sel,pred)))
 print(json.dumps({k:v for k,v in report.items()if k!='epochs_log'},indent=2))
if __name__=='__main__':main()
