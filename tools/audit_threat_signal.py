#!/usr/bin/env python3
"""Compare richer models to a fair *unclipped*, score-only calibration.
Also evaluate near equality, where saturated score changes cannot hide error.
Use exact Rust-exported delta and frozen holdouts; do not select models on this."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from train_threat import read,metrics
def score(exe,rows):
    mat=np.fromstring(subprocess.run([exe,'threat-features'],input='\n'.join(r['fen'] for r in rows)+'\n',text=True,capture_output=True,check=True).stdout,sep=' ',dtype=np.int32).reshape(len(rows),-1)
    return mat[:,0],mat[:,1]
p=argparse.ArgumentParser();p.add_argument('full');p.add_argument('conditioned');p.add_argument('control');p.add_argument('ind');p.add_argument('out');p.add_argument('data',nargs='+');a=p.parse_args()
rs=read(a.data);tr=[r for r in rs if r['split']=='train'];b,_=score(a.full,tr);y=np.array([r['white_cp']*(1 if r['fen'].split()[1]=='w' else -1)for r in tr]);grid=np.arange(-5000,5001,50)
# Estimate median label directly in widening neighborhoods. Monotone smoothing
# is a calibration control, not a set of geometric features.
label=np.array([np.median(y[np.argsort(np.abs(b-c))[:200]]) for c in grid]);label=gaussian_filter1d(median_filter(label,3),1)
keys={' '.join(r['fen'].split()[:4]) for r in rs};ind=[r for r in read([a.ind])if ' '.join(r['fen'].split()[:4])not in keys];b,z=score(a.full,ind);_,v=score(a.conditioned,ind);yy=np.array([r['white_cp']*(1 if r['fen'].split()[1]=='w' else -1)for r in ind])
c=json.loads(Path(a.control).read_text());small=np.rint(np.interp(b,c['origin']+np.arange(len(c['knots']))*c['step'],c['knots']));unbound=np.rint(np.interp(b,grid,label));models=dict(raw=b,bounded_scale=b+small,unbounded_score_only=unbound,full=b+z,conditioned_native=b+v,conditioned_calibrated=b+small+v)
res={key:{n:metrics(pred[mask],yy[mask])for n,pred in models.items()}for key,mask in [('all',np.ones(len(b),bool)),('balanced_raw_within_300cp',np.abs(b)<=300),('raw_outside_1000cp',np.abs(b)>1000)]}
Path(a.out).write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
