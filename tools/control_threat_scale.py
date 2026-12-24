#!/usr/bin/env python3
"""Held-out calibration-only control for a trained threat residual.
Train a smooth empirical prior using base evaluation as the *only* input.
Freeze before scoring held-out data. No fitting to held-out positions."""
import argparse,json
from pathlib import Path
from train_threat import read,encode,metrics
import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d
p=argparse.ArgumentParser();p.add_argument('engine');p.add_argument('independent');p.add_argument('report');p.add_argument('output');p.add_argument('data',nargs='+');a=p.parse_args()
rows=read(a.data);_,b,y=encode(a.engine,rows);tr=np.array([r['split']=='train' for r in rows]);grid=np.arange(-1600,1601,50);res=np.clip(y-b,-240,240);cal=[]
for center in grid:
    mask=tr & (np.abs(b-center)<80);cal.append(float(np.median(res[mask])) if np.any(mask) else 0.)
cal=np.rint(gaussian_filter1d(median_filter(cal,3),1)).clip(-240,240).astype(int)
def pred(x):return x+np.rint(np.interp(x,grid,cal)).astype(int)
keys={' '.join(r['fen'].split()[:4]) for r in rows};ind=[r for r in read([a.independent]) if ' '.join(r['fen'].split()[:4]) not in keys];_,bi,yi=encode(a.engine,ind)
out=dict(knots=list(map(int,cal)),origin=-1600,step=50,training=metrics(pred(b[tr]),y[tr]),validation=metrics(pred(b[~tr]),y[~tr]),independent=metrics(pred(bi),yi),note='Control is trained on grouped training rows only. Values outside the grid use the nearest endpoint.')
Path(a.report).write_text(json.dumps(out,indent=2)+'\n');Path(a.output).write_text('pub const CAL:[i16;65]=['+','.join(map(str,cal))+'];\n')
print(out['independent'])
