"""Evaluate all already-selected weights against identical static and move targets on test only."""
from pathlib import Path
import argparse,collections
import numpy as np
from distill import load_inputs,calibrate,CORE,TEACHERS,val,pair,proxy,Reference,writej
def run(work,prior):
    data,_,_,_=load_inputs(work,prior);cal=calibrate(data);rows=[(r,v)for r,v in data if r['split']=='test']
    refs={n:Reference(p)for n,p in [('warm-start',CORE/'networks/meepo-s5.nnue'),('sf-only',work/'sf-only.nnue'),('ensemble',work/'ensemble.nnue')]}
    result={}
    for name,ref in refs.items():
        err=collections.defaultdict(list);quota=collections.Counter()
        for r,v in rows:
            cp=ref.evaluate(r['fen']);q=float(proxy(cp));err['stockfish_proxy_mae'].append(abs(q-val(v['stockfish'],'stockfish',cal))/2)
            err['five_teacher_proxy_mae'].append(abs(q-np.median([val(v[t],t,cal)for t in TEACHERS]))/2)
            err['real_game_outcome_brier'].append(((q-r['observed_wdl'])/2)**2)
            for ts,metric in [(('stockfish',),'stockfish_top_vs_random'),(TEACHERS,'vote_top_vs_random')]:
                hi,lo,w=pair(r,v,ts)
                if w<=0:continue
                # Parent prefers the child with lower opponent static value.
                d=ref.evaluate(lo)-ref.evaluate(hi);err[metric].append(w*(float(d>0)+.5*float(d==0)));quota[metric]+=w
        result[name]={k:sum(a)/quota[k] if k in quota else np.mean(a) for k,a in err.items()}
    writej(work/'common-test.json',dict(rows=len(rows),metrics=result,note='Already frozen checkpoints; weighted rank concordance uses one deterministic legal alternative, not full legal move top-1 accuracy. Probability proxy is tanh(cp/400), not calibrated outcome probability. Real outcomes come overwhelmingly from SF wins.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('prior',type=Path);a=p.parse_args();run(a.work,a.prior)
