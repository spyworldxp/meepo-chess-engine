#!/usr/bin/env python3
"""Learn integer deltas to the frozen Akimbo network's two output vectors.
Original MIT inputs, bias, and architecture remain untouched. Search cost at
runtime is unchanged (the deltas are applied once on model initialization).
Whole-game holdouts. Trained against residual SF scores after calibrating the
original output scale. Excludes undisclosed outside weights or external games."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from train_threat import read,metrics
D=2048
def get(engine,rows):
    proc=subprocess.run([engine,'head-export'],input=('\n'.join(r['fen'] for r in rows)+'\n').encode(),capture_output=True,check=True)
    m=np.frombuffer(proc.stdout,dtype=[('base','<i4'),('sum','<i4'),('offset','<i2'),('mat','<u2'),('x','u1',(D,))])
    if len(m)!=len(rows):raise ValueError((len(m),len(rows)))
    y=np.array([r['white_cp']*(1 if r['fen'].split()[1]=='w' else -1)for r in rows])
    return m,y
def td(x,y):return np.sign(x)*(np.abs(x)//y)
def native(m,d):
    ret=[];d=d.astype(np.int32)
    for i in range(0,len(m),1024):
        t=m[i:i+1024];x=t['x'].astype(np.int32)
        # Rust sums are wrapping i32 at each half; i32 matmul follows the same sum.
        dot=(t['sum']+(x*x)@d).astype(np.int32).astype(np.int64)
        raw=td((td(dot,255)+t['offset'].astype(np.int64))*400,255*64)
        ret.extend(np.clip(td(raw*t['mat'].astype(np.int64),1024),-29000,29000))
    return np.array(ret)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('engine');p.add_argument('akimbo');p.add_argument('scale');p.add_argument('output');p.add_argument('report');p.add_argument('independent');p.add_argument('data',nargs='+');p.add_argument('--unbounded',action='store_true',help='Fit unrestricted 1D score calibration on training games only.');p.add_argument('--epochs',type=int,default=30);p.add_argument('--seed',type=int,default=7252);a=p.parse_args()
    rows=read(a.data);m,y=get(a.engine,rows);tr=np.array([r['split']=='train' for r in rows]);dev=~tr
    assert np.array_equal(native(m,np.zeros(D)),m['base'])
    control=json.loads(Path(a.scale).read_text());knots=control['knots'];grid=control['origin']+np.arange(len(knots))*control['step'];shift=lambda b:np.rint(np.interp(b,grid,knots)).astype(int)
    # Fairer, unrestricted score-only calibration. A bounded 240cp curve
    # explains too little at saturated native evaluations and rewards rescaling.
    # Compute using training games ONLY; no holdout labels determine this curve.
    if a.unbounded:
        from scipy.ndimage import gaussian_filter1d,median_filter
        grid=np.arange(-5000,5001,50);tb=m['base'][tr];ty=y[tr]
        labels=gaussian_filter1d(median_filter(np.asarray([np.median(ty[np.argsort(np.abs(tb-c))[:200]]) for c in grid]),3),1)
        shift=lambda z:np.rint(np.interp(z,grid,labels)).astype(int)-z
    # Network output rows are immediately after INPUT=3072 embeddings and one bias row.
    orig=np.frombuffer(Path(a.akimbo).read_bytes(),dtype='<i2',count=D,offset=(3072+1)*1024*2).astype(np.int32)
    assert np.max(np.abs(orig))<=128
    q=lambda w:np.clip(np.rint(w),np.maximum(-12,-128-orig),np.minimum(12,128-orig)).astype(np.int32)
    x=m['x'].astype('float32')/255; x*=x; x*=((m['mat'].astype('float32')/1024)*(400/64)/96)[:,None]
    b=m['base'].astype(np.int32);cal=b+shift(b);target=np.clip(y-cal,-480,480).astype('float32')/96
    weight=(.25+.75/(1+(cal/350)**2)).astype('float32'); co=np.zeros(D,'f');mom=co.copy();v=co.copy();it=0;rng=np.random.default_rng(a.seed);bounds=np.array([.25,.5,.75,1.]);best=None;log=[]
    for epoch in range(a.epochs):
        for ix in np.array_split(rng.permutation(np.where(tr)[0]),max(1,sum(tr)//384)):
            # Straight-through quantization after six warming epochs.
            w=co if epoch<6 else co+.65*(q(co)-co).astype('float32')
            s=x[ix];err=s@w-target[ix];deriv=np.clip(err,-1,1)*weight[ix]/weight[ix].sum();grad=s.T@deriv+.00015*co
            it+=1;mom=.9*mom+.1*grad;v=.999*v+.001*grad*grad
            co-=.018/(1+epoch*.04)*(mom/(1-.9**it))/(np.sqrt(v/(1-.999**it))+1e-7);np.clip(co,-12,12,out=co)
        sel=[]
        for g in bounds:
            d=q(co*g); n=native(m[dev],d);applied=n+shift(b[dev]);met=metrics(applied,y[dev]);sel.append((met['wdl_mse'],g,d,met))
        loss,g,d,met=min(sel,key=lambda r:r[0]);log.append(dict(epoch=epoch+1,gain=float(g),changed=int((d!=0).sum()),**met))
        if best is None or loss<best[0]:best=(loss,epoch+1,float(g),d.copy())
    _,epoch,g,d=best;raw=b'MHEAD001'+d.astype(np.int8).tobytes();Path(a.output).write_bytes(raw)
    def score(m,y):
        ba=m['base'];new=native(m,d);return dict(base=metrics(ba,y),tuned_native=metrics(new,y),scale_only=metrics(ba+shift(ba),y),tuned_calibrated=metrics(new+shift(ba),y))
    keys={' '.join(r['fen'].split()[:4])for r in rows};ind=[r for r in read([a.independent]) if ' '.join(r['fen'].split()[:4]) not in keys];mi,yi=get(a.engine,ind)
    parity=Path(a.report).with_suffix('.parity.tsv');ids=rng.choice(len(ind),256,replace=False);pred=native(mi[ids],d);parity.write_text(''.join(f"{ind[i]['fen']}\t{v}\n" for i,v in zip(ids,pred)))
    report=dict(architecture='frozen Akimbo MIT 1024+1024 hidden vectors, original 8-bit quantized additive output-weight deltas, no new inference steps per position',unbounded_calibration=a.unbounded,parameters=D,changed_weights=int((d!=0).sum()),max_abs_update=int(np.max(np.abs(d))),epoch=epoch,gain=g,seed=a.seed,training=score(m[tr],y[tr]),validation=score(m[dev],y[dev]),independent=score(mi,yi),epochs_log=log,model_sha256=hashlib.sha256(raw).hexdigest())
    Path(a.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='epochs_log'},indent=2))
if __name__=='__main__':main()
