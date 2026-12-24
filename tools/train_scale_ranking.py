#!/usr/bin/env python3
"""Regularized list preference adaptation of the existing MIT output vectors.
Fit on whole-game train splits, select integer adapter/regularization using val
only; test displayed only once after the decision. Phase experts are three
small alternative fused output heads, with a common learned vector plus shrink-
age of phase-specific residuals. No extra dot product per engine evaluation.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from train_teacher_head import get,native,D,td

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('engine','data','model','report'):ap.add_argument(k)
    ap.add_argument('--phase',action='store_true');ap.add_argument('--iterations',type=int,default=100)
    a=ap.parse_args();roots=[json.loads(l)for l in Path(a.data).read_text().splitlines()]
    leaves=[];scores=[];teacher=[];initial=[];sign=[];groups=[];split=[];start=0
    for r in roots:
        for c in r['candidates']:
            leaves.append(dict(fen=c['leaf'],white_cp=0));scores.append(c['baseline_cp']);teacher.append(c['teacher_cp']);initial.append(c['initial_cp']);sign.append(c['leaf_root_sign'])
        groups.append(np.arange(start,len(leaves)));start=len(leaves);split.append(r['split'])
    sp=np.array(split);sc=np.asarray(scores);tc=np.asarray(teacher);init=np.asarray(initial);sg=np.asarray(sign)
    mf,_=get(a.engine,leaves);assert np.array_equal(native(mf,np.zeros(D,'i4')),mf['base'])
    bucket=np.digitize(mf['mat'],[811,901])if a.phase else np.zeros(len(leaves),int)
    k=3 if a.phase else 1
    ax=mf['x'].astype('f')/255;ax*=ax;ax*=((mf['mat'].astype('f')/1024)*(400/64)/96*sg)[:,None]
    I=[];J=[];R=[];W=[]
    for root,ids in enumerate(groups):
        pairs=[]
        for i0,i in enumerate(ids):
            for j in ids[i0+1:]:
                gap=tc[i]-tc[j]
                if abs(gap)<12:continue
                if gap<0:i1,j1=j,i
                else:i1,j1=i,j
                # Downweight shallow/deep preference flips, but never silently
                # mark the teacher labels as ground truth.
                stability=.45 if init[i1]-init[j1]<0 else 1.
                if roots[root]['deep']:stability*=1.2
                pairs.append((i1,j1,stability*min(2.,max(.25,abs(gap)/65))))
        if pairs:
            for i,j,w in pairs:I.append(i);J.append(j);R.append(root);W.append(w/len(pairs))
    I=np.array(I);J=np.array(J);R=np.array(R);W=np.array(W,'f')
    T=expit(np.clip((tc[I]-tc[J])/65,0,15));B=(sc[I]-sc[J])/96
    def met(pr,which):
        pidx=sp[R]==which;pi=(pr[I[pidx]]-pr[J[pidx]])/96
        reg=[];agr=[]
        for r in np.where(sp==which)[0]:
            ids=groups[r];best=ids[np.argmax(pr[ids])];reg.append(int(max(tc[ids])-tc[best]));agr.append(reg[-1]==0)
        return dict(roots=len(reg),pairs=int(pidx.sum()),best_fraction=float(np.mean(agr)),teacher_regret_cp=float(np.mean(reg)),pair_accuracy=float(np.mean(pi>0)+.5*np.mean(pi==0)),pair_cross_entropy=float(np.average(np.logaddexp(0,pi)-T[pidx]*pi,weights=W[pidx])))
    base_val=met(sc,'validation')
    # Optimize with the training sample only; parameters are dimensionless
    # changes in original output-weight integer units.
    leaves_train=np.unique(np.concatenate([groups[r]for r in np.where(sp=='train')[0]]))
    rev=np.full(len(leaves),-1,int);rev[leaves_train]=np.arange(len(leaves_train));tr=sp[R]=='train'
    ai,aj=rev[I[tr]],rev[J[tr]];assert min(ai.min(),aj.min())>=0
    Am=ax[leaves_train];BM=bucket[leaves_train];B0=B[tr];target=T[tr];wt=W[tr]/W[tr].sum()
    # Contiguous phase slices to avoid repeated advanced-index copies in L-BFGS.
    idx=[np.where(BM==b)[0]for b in range(k)];A=[np.ascontiguousarray(Am[q])for q in idx]
    nparams=D*(k+1 if a.phase else 1)
    def expand(w):
        z=w.reshape(-1,D)
        return z[:1]+z[1:] if a.phase else z
    def objective(w,lam):
        z=expand(w).astype('f');corr=np.empty(len(Am),'f')
        for g in range(k):corr[idx[g]]=A[g]@z[g]
        pred=B0+corr[ai]-corr[aj]
        err=(expit(pred)-target)*wt
        dz=np.bincount(ai,weights=err,minlength=len(Am))-np.bincount(aj,weights=err,minlength=len(Am))
        grad=np.array([A[g].T@dz[idx[g]].astype('f')for g in range(k)])
        if a.phase:grad=np.vstack((grad.sum(axis=0),grad))
        penalty=np.full(nparams,lam)
        if a.phase:penalty[D:]*=3
        return float(np.dot(wt,np.logaddexp(0,pred)-target*pred)+.5*np.dot(penalty,w*w)),grad.flatten().astype('d')+penalty*w
    def quant(w,g):
        return np.clip(np.rint(expand(w)*4*g),-32,32).astype('i4')
    def correction(ids,d):
        result=np.empty(len(ids),'i8')
        for g in range(k):
            loc=np.where(bucket[ids]==g)[0]
            for start in range(0,len(loc),1024):
                pos=loc[start:start+1024];r=mf[ids[pos]];u=r['x'].astype('i4')
                z=td(r['sum'].astype('i8')*4+np.einsum('ij,j->i',u*u,d[g],dtype=np.int64),4).astype('i4').astype('i8')
                raw=td((td(z,255)+r['offset'].astype('i8'))*400,255*64)
                result[pos]=np.clip(td(raw*r['mat'].astype('i8'),1024),-29000,29000)
        return result
    val=np.unique(np.concatenate([groups[r]for r in np.where(sp=='validation')[0]]))
    logs=[];best=(base_val['pair_cross_entropy'],0,0.,0.,np.zeros((k,D),'i4'))
    # Fixed regularizers and gains; validation only, zero adapter is a real
    # competitor. No selection from held-out game results.
    w=np.zeros(nparams)
    for lam in [0.0003,0.0001,0.00003,0.00001]:
        opt=minimize(lambda z:objective(z,lam),w,method='L-BFGS-B',jac=True,bounds=[(-6,6)]*nparams,options=dict(maxiter=a.iterations,ftol=2e-7,gtol=2e-6,maxcor=8))
        w=opt.x
        for gain in [.5,1.,1.5]:
            d=quant(w,gain);p=sc.copy();p[val]+=sg[val]*(correction(val,d)-mf['base'][val]);me=met(p,'validation')
            pen=int(np.sum(d*d));obj=me['pair_cross_entropy'];logs.append(dict(lam=lam,gain=gain,iterations=int(opt.nit),changed=int(np.count_nonzero(d)),**me))
            if (obj,pen)<best[:2]:best=(obj,pen,lam,gain,d.copy())
        print(f'lambda {lam}: train objective {opt.fun:.6f}, val {best[0]:.6f} (zero {base_val["pair_cross_entropy"]:.6f})',flush=True)
    _,_,lam,gain,d=best
    native_scores=correction(np.arange(len(sc)),d);pred=sc+sg*(native_scores-mf['base'])
    raw=(b'MHSCALE1' if a.phase else b'MHQ40001')+d.astype('i1').tobytes()
    Path(a.model).write_bytes(raw);rng=np.random.default_rng(71429)
    parity=np.concatenate([rng.choice(np.where(bucket==b)[0],min(128,sum(bucket==b)),replace=False)for b in range(k)])
    Path(a.report).with_suffix('.parity.tsv').write_text(''.join(f"{leaves[i]['fen']}\t{native_scores[i]}\n"for i in parity))
    report=dict(architecture='three material-phase q4 output adapters sharing a regularized common head' if a.phase else 'single q4 output adapter',units_per_original_weight=4,phase_bounds_scaled_material=[811,901] if a.phase else [],lambda_selected=lam,gain=gain,changed_weights=int(np.count_nonzero(d)),max_abs_delta=int(abs(d).max()),validation_beats_zero=bool(best[0]<base_val['pair_cross_entropy']),data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),model_sha256=hashlib.sha256(raw).hexdigest(),splits={q:dict(baseline=met(sc,q),candidate=met(pred,q))for q in ('train','validation','test')},phase_counts=[int(sum(bucket==b))for b in range(k)],validation_grid=logs)
    Path(a.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k!='validation_grid'},indent=2))
if __name__=='__main__':main()
